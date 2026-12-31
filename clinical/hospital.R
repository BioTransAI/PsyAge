# Count distinct prevalent disease classes (all 49). Censoring, later admissions
# and the candidate event itself cannot enter the prior burden term.
h[,prior:=!is.na(dt)&dt<=a$mhq_date[ix]]
h[,ambiguous:=undated&!prior]
a[,burden:=log1p(tabulate(h$ix[h$prior],nbins=nrow(a)))]
a[!hosp_ok|seq_len(.N)%in%h$ix[h$ambiguous],burden:=NA_real_]
h[ambiguous==TRUE,dt:=NA_integer_]
setkey(h,condition_id,ix)
risk <- function(code){
    sx <- screen$sex_limit[match(code,screen$condition_id)]
    dx <- h[.(code),nomatch=NULL]
    ok <- a$eligible & (is.na(sx)|a$sex==sx)
    prevailing <- sum(ok[dx$ix]&dx$prior)
    unresolved <- sum(ok[dx$ix]&dx$ambiguous)
    ok[dx$ix[dx$prior|dx$ambiguous]] <- FALSE
    ii <- which(ok)
    onset <- rep(NA_integer_,nrow(a))
    onset[dx$ix] <- dx$dt
    finish <- pmin(onset[ii],a$hstop[ii],na.rm=TRUE)
    ev <- as.integer(!is.na(onset[ii])&onset[ii]==finish)
    died <- !is.na(a$death_date[ii])&a$death_date[ii]==finish
    days0 <- finish-a$mhq_date[ii]
    stopifnot(all(days0>0))
    list(ii=ii,days=days0,event=ev,
         qc=data.table(condition_id=code,n=length(ii),events=sum(ev),
                       prior_n=prevailing,undated_n=unresolved,person_years=sum(days0)/365.25,
                       median_years=median(days0/365.25),
                       same_day=sum(died&ev==1L),death_censored=sum(died&ev==0L),
                       n_missing_20528=sum(is.na(a$q20528[ii])),
                       n_missing_burden=sum(is.na(a$burden[ii]))))
}
qc <- rbindlist(lapply(screen$condition_id,function(code)risk(code)$qc))
qc[, `:=`(condition=screen$condition,included=events>100L)]
K <- sum(qc$included)
emit(qc,"inpatient_screen")
if(!demo && K!=42L)warning("The number of eligible conditions differs from the manuscript. Verify linkage and cohort.")
message("Eligible inpatient conditions: ",K," of 49")

# One Efron fit per risk set. Preserve non-estimable rows in the denominator.
model_row <- function(d,code,nm,entry=0L){
    vars <- switch(nm,extended=scales,burden="burden",illness="q20528",
                   both=c("burden","q20528"),character())
    row <- data.table(condition_id=code,model=nm,entry_day=entry,
                      n=nrow(d),events=sum(d$event),K=K,HR=NA_real_,lower=NA_real_,
                      upper=NA_real_,p=NA_real_,status="not_estimated",detail="events_le_100")
    f <- NULL
    if(row$events>100L){
        attempt <- capture(fit(d,c(base,vars),need_x=nm=="main"))
        row[,detail:=attempt$detail]
        f <- attempt$value
        if(!is.null(f))row[,`:=`(HR=f$hr[1],lower=f$hr[2],upper=f$hr[3],p=f$p,status="ok")]
    }
    row[,p_bonf:=pmin(1,p*K)]
    if(nm=="main"){
        ph <- if(!is.null(f))ph_test(f$f) else list(p=NA_real_,source="unavailable",detail="")
        row[, `:=`(PH_paa=ph$p,PH_paa_bonf=pmin(1,ph$p*K),ph_method=ph$source,ph_detail=ph$detail)]
    }
    if(entry==730L || nm%in%c("illness","burden")){
        row[, `:=`(K_pooled=4L*K,p_bonf_pooled=pmin(1,p*4L*K))]
    }
    # These four conditions prompted a tolerance check in the study.
    if(code%in%c("LTC12","LTC13","LTC30","LTC40") && nm%in%c("matched","both") && !is.null(f)){
        terms <- keep_terms(d,c(base,vars))
        first <- do_fit(d,terms,ctrl)
        second <- do_fit(d,terms,tight)
        cols <- c("HR","lower","upper")
        delta <- max(abs(log(unlist(first[cols]))-log(unlist(second[cols]))))
        row[, `:=`(warning_terms=first$warning_terms,paa_flagged=first$paa_flagged,
                  tight_warning_terms=second$warning_terms,tight_paa_flagged=second$paa_flagged,
                  tight_HR=second$HR,tight_lower=second$lower,tight_upper=second$upper,
                  max_abs_log_delta=delta,stable_1e_4=delta<=tolerance,
                  diagnostic_ok=first$usable && second$usable && !first$paa_flagged &&
                                !second$paa_flagged && delta<=tolerance)]
    }
    row
}

analyse_condition <- function(code){
    r <- risk(code)
    d <- a[r$ii,c(base,"burden","q20528",scales),with=FALSE]
    d[, `:=`(days=r$days,event=r$event)]
    main <- model_row(fill_cov(d),code,"main")
    timing <- one_ph(data.table(events=main$events,status="not_estimated",detail=""),
                     r$ii,r$days,r$event)
    setnames(timing,c("status","detail"),c("interaction_status","interaction_detail"))
    timing[,events:=NULL]
    main <- cbind(main,timing)
    if(!isTRUE(main$p_bonf<.05))return(main)

    # Separate comparisons. Each pair or group keeps one common risk set.
    s <- fill_cov(d[complete.cases(d[,..scales])])
    s[,self_health:=factor(self_health)]
    for(k in setdiff(scales,"self_health")){
        if(nrow(s)>1 && sd(s[[k]])>0)set(s,j=k,value=as.numeric(scale(s[[k]])))
    }
    rows <- list(main,model_row(s,code,"restricted"),model_row(s,code,"extended"))
    u <- d[!is.na(q20528) & is.finite(burden)]
    for(start in c(0L,730L)){
        z <- fill_cov(u[days>start])
        z[, `:=`(days=days-start,q20528=factor(q20528))]
        names0 <- if(start==0L)c("matched","burden","illness","both") else c("matched","both")
        for(nm in names0)rows[[length(rows)+1L]] <- model_row(z,code,nm,start)
    }
    rbindlist(rows,fill=TRUE)
}
if(K>0L){
    res <- rbindlist(lapply(qc[included==TRUE,condition_id],analyse_condition),fill=TRUE)
    res[,condition:=screen$condition[match(condition_id,screen$condition_id)]]
    stopifnot(nrow(res[model=="main"])==K,!anyDuplicated(res,by=c("condition_id","model","entry_day")))
    emit(res,"inpatient_models")
}
