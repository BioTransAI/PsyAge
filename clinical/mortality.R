limits <- c(nov2022="2022-11-30",sep2022="2022-09-30")
candidates <- names(limits)
cutday <- 730L
scales <- c("phq9","gad7","neuroticism","self_health")
models <- list(base=character(),matched=character(),burden="burden",illness="q20528",
               both=c("burden","q20528"),full=c("burden","q20528",scales))
# Modeling family sizes are fixed before fitting and do not depend on estimability.
nfits <- length(candidates)*length(models)
all_k <- 5L*nfits # 2 period effects + 1 landmark + 1 joint test + 1 contrast
stopifnot(nfits==12L,all_k==60L)
a[,same_sample:=hosp_ok & complete.cases(a[,c("burden","q20528",scales),with=FALSE])]
# The interview date is time zero. Tied death and censoring dates count as deaths.
make_population <- function(cut) {
  stopday <- pmin(day(cut),a$death_date,a$loss_date,na.rm=TRUE)
  at <- which(a$death_ok & stopday>a$mhq_date)
  z <- a[at]
  z[,exit:=stopday[at]]
  z[,':='(days=exit-mhq_date,event=as.integer(!is.na(death_date)&death_date==exit))]
  stopifnot(nrow(z)>0L,all(z$days>0L),!anyNA(z$event))
  z
}
person_time <- function(d,e) {
  q <- if(length(d))quantile(d/365.25,c(.25,.5,.75),names=FALSE) else rep(NA_real_,3)
  data.table(n=length(d),events=sum(e),person_years=sum(d)/365.25,
             q25_years=q[1L],median_years=q[2L],q75_years=q[3L])
}
periods <- function(x) {
  late <- x$days>cutday
  z <- rbind(person_time(pmin(x$days,cutday),x$event*(!late)),
             person_time(x$days[late]-cutday,x$event[late]))
  stopifnot(sum(z$events)==sum(x$event),abs(sum(z$person_years)-sum(x$days)/365.25)<1e-6)
  z[,period:=c("early","late")]
  z
}
# Piecewise model has one common coefficient for each adjustment variable.
# Landmark: refit all coefficients among participants alive and under observation
# strictly beyond day 730. Exclude early censors and early deaths; reset time.
prepare_model <- function(x,vars,landmark) {
  ix <- if(landmark)which(x$days>cutday)else seq_len(nrow(x))
  keep <- c(cov_names,vars,"days","event","paa_z")
  d <- as.data.table(fill_cov(x[ix,..keep]))
  if(landmark)d[,days:=days-cutday]
  for(nm in intersect(vars,c("q20528","self_health")))set(d,j=nm,value=factor(d[[nm]]))
  for(nm in intersect(vars,c("phq9","gad7","neuroticism"))) {
    s <- sd(d[[nm]])
    if(!is.finite(s)||s<=0)stop("Uninformative comparator ",nm)
    set(d,j=nm,value=(d[[nm]]-mean(d[[nm]]))/s)
  }
  if(anyNA(d) || any(d$days<=0L))stop("Invalid follow-up or model data")
  d
}
fit_model <- function(d,vars,landmark) {
  terms0 <- c(cov_names,vars)
  adj <- terms0[vapply(terms0,function(k)uniqueN(d[[k]])>1L,logical(1))]
  if(!all(vars%in%adj))stop("Added adjustment cannot be estimated")
  exposed <- "paa_z"
  if(!landmark) {
    late <- d$days>cutday
    i <- c(seq_len(nrow(d)),which(late))
    islate <- seq_along(i)>nrow(d)
    nevent <- sum(d$event)
    d <- d[i]
    d[,entry:=as.integer(islate)*cutday]
    d[entry==0L & days>cutday,':='(days=cutday,event=0L)]
    d[,':='(paa_early=paa_z*(!islate),paa_late=paa_z*islate)]
    stopifnot(all(d$entry<d$days),nevent==sum(d$event))
    resp <- "Surv(entry,days,event)"
    exposed <- c("paa_early","paa_late")
  } else resp <- "Surv(days,event)"
  f <- coxph(reformulate(c(adj,exposed),resp),data=d,ties="efron",na.action=na.fail,
             singular.ok=TRUE,x=FALSE,y=TRUE,control=coxph.control(iter.max=50L))
  if(f$n!=nrow(d)||f$nevent!=sum(d$event)||any(!is.finite(f$loglik))||f$iter>=50L)
    stop("Cox model incomplete or failed to converge")
  b <- coef(f)[exposed]
  V <- vcov(f)[exposed,exposed,drop=FALSE]
  if(any(!is.finite(b))||any(!is.finite(V))||any(diag(V)<=0))stop("PAA coefficient not estimable")
  if(anyNA(coef(f)))warning("Aliased adjustment coefficient")
  list(b=as.numeric(b),V=V)
}

evaluate <- function(x,modelname,scenario) {
  vars <- models[[modelname]]
  tt <- periods(x)
  pair <- rbind(tt,copy(tt[2L])[,period:="landmark730"])
  pair[,':='(scenario=scenario,cutoff=limits[[scenario]],model=modelname,
             HR=NA_real_,lower=NA_real_,upper=NA_real_,log_HR=NA_real_,se=NA_real_,
             p=NA_real_,status="not_estimated",detail="",warning="")]
  tests <- cbind(person_time(x$days,x$event)[c(1L,1L)],data.table(
     test=c("PAA_joint_Wald","late_vs_early_Wald"),df=c(2L,1L),stat=NA_real_,p=NA_real_,
     ratio_late_vs_early=NA_real_,ratio_lower=NA_real_,ratio_upper=NA_real_,
     status="not_estimated",detail="",warning=""))
  tests[,':='(scenario=scenario,cutoff=limits[[scenario]],model=modelname)]
  for(lm in c(FALSE,TRUE)) {
    j <- if(lm)3L else 1:2
    caution <- character()
    ans <- tryCatch(withCallingHandlers({
      if(any(pair$events[j]==0L))stop("No deaths in a required period")
      z <- fit_model(prepare_model(x,vars,lm),vars,lm)
      if(!lm) {
        z$joint <- drop(crossprod(z$b,solve(z$V,z$b)))
        z$diff <- z$b[2L]-z$b[1L]
        z$v <- drop(crossprod(c(-1,1),z$V%*%c(-1,1)))
        if(!is.finite(z$joint)||z$joint<0||!is.finite(z$v)||z$v<=0)stop("Invalid joint covariance")
      }
      z
    },warning=function(w){
      caution <<- unique(c(caution,conditionMessage(w)))
      invokeRestart("muffleWarning")
    }),error=function(e)list(error=conditionMessage(e)))
    msg <- substr(gsub("[\r\n]+"," ",paste(caution,collapse=" / ")),1,250)
    pair[j,warning:=msg]
    if(!lm) tests[,warning:=msg]
    if(!is.null(ans$error)){
      reason <- substr(gsub("[\r\n]+"," ",ans$error),1,250)
      pair[j,detail:=reason]
      if(!lm)tests[,detail:=reason]
      next
    }
    est <- ans$b
    serr <- sqrt(diag(ans$V))
    pair[j,':='(log_HR=est,se=serr,HR=exp(est),lower=exp(est-qnorm(.975)*serr),
                 upper=exp(est+qnorm(.975)*serr),p=2*pnorm(-abs(est/serr)),status="ok")]
    if(!lm) {
      tests[,stat:=c(ans$joint,ans$diff^2/ans$v)]
      tests[,':='(p=pchisq(stat,df=df,lower.tail=FALSE),status="ok")]
      tests[2L,':='(ratio_late_vs_early=exp(ans$diff),
                    ratio_lower=exp(ans$diff-qnorm(.975)*sqrt(ans$v)),
                    ratio_upper=exp(ans$diff+qnorm(.975)*sqrt(ans$v)))]
    }
  }
  stopifnot(pair$n[2L]==pair$n[3L],pair$events[2L]==pair$events[3L])
  list(effects=pair,tests=tests)
}
window_fit <- function(title) {
  x <- make_population(limits[[title]])
  followup <- person_time(x$days,x$event)
  followup[, `:=`(scenario=title,cutoff=limits[[title]],n_scored=nrow(a),
           matched_n=sum(x$same_sample),matched_events=sum(x$event[x$same_sample]),
           deaths_by_day730=sum(x$days<=cutday & x$event==1L),
           censored_by_day730=sum(x$days<=cutday & x$event==0L),
           landmark_n=sum(x$days>cutday),landmark_events=sum(x$days>cutday & x$event==1L))]
  common <- x[same_sample==TRUE]
  tmp <- lapply(names(models),function(k) {
    message(format(Sys.time(),"%H:%M:%S")," All-cause mortality ",title," ",k)
    rows <- evaluate(if(k=="base")x else common,k,title)
    invisible(gc(FALSE))
    rows
  })
  list(followup=followup,effects=rbindlist(lapply(tmp,"[[","effects")),
       tests=rbindlist(lapply(tmp,"[[","tests")))
}
run <- lapply(candidates,window_fit)
combine <- function(k)rbindlist(lapply(run,"[[",k),use.names=TRUE)
effects <- combine("effects")
tests <- combine("tests")
followup <- combine("followup")
stopifnot(nrow(effects)==3L*nfits,nrow(tests)==2L*nfits,
          !anyDuplicated(effects,by=c("model","scenario","period")),
          !anyDuplicated(tests,by=c("model","scenario","test")),
          identical(followup$scenario,names(limits)),
          all(diff(followup$events)<=0),all(diff(followup$person_years)<=0))
effects[,family:=ifelse(period=="landmark730","landmark","period_effect")]
effects[,K:=ifelse(period=="landmark730",nfits,2L*nfits)]
tests[,':='(family="joint_and_time_contrast",K=2L*nfits)]
for(d in list(effects,tests)){
  d[,':='(p_bonf=pmin(1,p*K),K_all=all_k,p_bonf_all=pmin(1,p*all_k))]
  stopifnot(all(d[status=="ok",is.finite(p)&p>=0&p<=1]))
  if(nrow(d[status!="ok"]))message(nrow(d[status!="ok"])," non-estimable results; K retained")
}
for(d in list(effects,tests)) {
  setcolorder(d,c("scenario","cutoff","model",if("period"%in%names(d))"period" else "test",
                  "n","events","person_years"))
}
setcolorder(followup,c("scenario","cutoff","n","events","person_years"))
emit(effects,"mortality_effects")
emit(tests,"mortality_tests")
emit(followup,"mortality_followup")
