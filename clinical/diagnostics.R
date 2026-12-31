# Keep warnings (including infinite nuisance estimates) alongside each result.
capture <- function(expr) {
    notices <- character()
    x <- tryCatch(withCallingHandlers(expr,warning=function(w){
        notices <<- c(notices,conditionMessage(w))
        invokeRestart("muffleWarning")
    }),error=function(e){
        notices <<- c(notices,conditionMessage(e))
        NULL
    })
    list(value=x,detail=gsub("[\r\n]+"," ",paste(unique(notices),collapse=" | ")))
}
fit <- function(d,variables,need_x=FALSE){
    vars <- variables[vapply(variables,function(k)uniqueN(d[[k]])>1L,logical(1L))]
    if(!"paa_z"%in%vars) stop("Constant PAA")
    if(length(setdiff(variables,c(base,vars)))) stop("No variation in additional covariate")
    f <- coxph(reformulate(vars,"Surv(days,event)"),data=d,ties="efron",na.action=na.fail,
               x=need_x,y=TRUE,singular.ok=TRUE,control=coxph.control(iter.max=50L))
    stopifnot(f$n==nrow(d),f$nevent==sum(d$event),all(is.finite(f$loglik)))
    if(f$iter>=50L)stop("Cox model reached iteration limit")
    b <- unname(coef(f)["paa_z"])
    se <- unname(sqrt(vcov(f)["paa_z","paa_z"]))
    h0 <- exp(b+c(0,-1,1)*qnorm(.975)*se)
    if(!is.finite(se)||se<=0||any(!is.finite(h0)|h0<=0))stop("Unidentified PAA coefficient")
    alias <- names(coef(f))[is.na(coef(f))]
    if(length(alias)) warning("Aliased coefficients: ",paste(alias,collapse=","))
    list(f=f,hr=h0,p=2*pnorm(-abs(b/se)),rank=sum(is.finite(coef(f))))
}

# cox.zph computes all coefficient tests and residuals even when the only
# diagnostic required is that for PAA. If an unrelated test is singular,
# derive the very same 1-df score test from the Efron per-death-time partial
# likelihood score/information. No rows or estimable covariates are dropped.
# This is specific to the unweighted, unstratified, right-censored models here.
km_paa <- function(f){
    stopifnot(f$method=="efron",ncol(f$y)==2L,is.null(f$strata),is.null(f$weights))
    d <- coxph.detail(f)
    if(length(d$time)<2L||sum(d$nevent)!=f$nevent||any(diff(d$time)<=0))
        stop("Invalid KM event grid")
    # KM failure function just before each event time, centred over events.
    g <- 1-c(1,head(cumprod(1-d$nevent/d$nrisk),-1L))
    g <- g-weighted.mean(g,d$nevent)
    j <- match("paa_z",names(coef(f)))
    keep <- which(!is.na(coef(f)))
    m <- length(keep)
    if(!j%in%keep||!identical(colnames(d$score),names(coef(f)))) stop("No PAA term")
    i00 <- apply(d$imat[keep,keep,,drop=FALSE],1:2,sum)
    i01 <- matrix(d$imat[keep,j,,drop=FALSE],nrow=m)%*%g
    i11 <- sum(g*g*d$imat[j,j,])
    info <- rbind(cbind(i00,i01),c(i01,i11))
    s <- sum(d$score[,j]*g)
    scale <- sqrt(diag(info))
    if(any(!is.finite(scale)|scale<=0))stop("Nonpositive information in PAA score test")
    corr <- info/outer(scale,scale)
    if(!is.finite(s)||rcond(corr)<1e-12)stop("Singular standardised PAA score information")
    U <- c(rep(0,m),s/scale[m+1L])
    chi <- sum(forwardsolve(t(chol(corr)),U)^2)
    if(!is.finite(chi))stop("Invalid score statistic")
    pchisq(chi,df=1,lower.tail=FALSE)
}
ph_test <- function(f){
    direct <- capture({
        z <- cox.zph(f,transform="km",terms=FALSE,global=FALSE)$table["paa_z","p"]
        if(!is.finite(z)||z<0||z>1)stop("Non-finite cox.zph result")
        unname(z)
    })
    if(!is.null(direct$value)) return(list(p=direct$value,source="cox.zph",detail=direct$detail))
    fallback <- capture(km_paa(f))
    list(p=if(is.null(fallback$value)) NA_real_ else fallback$value,
         source=if(is.null(fallback$value))"unavailable" else "KM_PAA_score",
         detail=paste0("cox.zph: ",direct$detail,
                       if(nzchar(fallback$detail))paste0(" | KM score: ",fallback$detail)else ""))
}
one_ph<-function(row,ii,t0,event0){
  early<-sum(event0[t0<=730L]); late<-sum(event0[t0>730L])
  row[,':='(events_early=early,events_late=late)]
  if(!early||!late) {
    row[,status:="empty_time_band"]
    return(row)
  }
  tryCatch({
    d<-fill_cov(a[ii,..base])
    vars<-keep_terms(d,base)
    k<-c(seq_along(ii),which(t0>730L))
    q<-d[k]
    second<-seq_along(k)>length(ii)
    q[,':='(enter=730L*second,exit=ifelse(second,t0[k],pmin(t0[k],730L)),
           status0=as.integer(event0[k]==1L & second==(t0[k]>730L)),
           paa_after=paa_z*second)]
    stopifnot(sum(q$status0)==row$events,all(q$exit>q$enter))
    f<-coxph(reformulate(c(vars,"paa_after"),"Surv(enter,exit,status0)"),data=q,
             ties="efron",na.action=na.fail,singular.ok=TRUE,control=coxph.control(iter.max=50L))
    coef_names<-c("paa_z","paa_after")
    b<-unname(coef(f)[coef_names]);v<-vcov(f)[coef_names,coef_names]
    se<-sqrt(c(v[1L,1L],sum(v),v[2L,2L]))
    if(!all(is.finite(c(b,se)))||any(se<=0)) stop("Non-estimable period-specific effect")
    ph<-2*pnorm(-abs(b[2]/se[3]))
    e<-exp(b[1]+qnorm(.975)*se[1]*c(0,-1,1))
    l<-exp(sum(b)+qnorm(.975)*se[2]*c(0,-1,1))
    if(!all(is.finite(c(e,l)))||any(c(e,l)<=0))stop("Non-finite limits")
    row[,':='(early_HR=e[1],early_lower=e[2],early_upper=e[3],late_HR=l[1],
             late_lower=l[2],late_upper=l[3],p_interaction=ph,
             p_interaction_bonf=min(1,K*ph),status="ok")]
  },error=function(e)row[,detail:=conditionMessage(e)])
  row
}

# Sensitivity to convergence tolerance in the affected history models.
ctrl <- coxph.control(iter.max=50L)
# Change ONLY convergence tolerance, preserving toler.inf and toler.chol.
tight <- ctrl
tight$eps <- 1e-11
stopifnot(tight$toler.chol<tight$eps, tight$eps<ctrl$eps)
tolerance <- 1e-4

# Match warning indices to the actual fitted design. Verify treatment contrasts
# against the observed dummy column rather than guessing category counts.
column_term <- function(f,d,j) {
    nm <- names(f$assign)[vapply(f$assign,function(i)j%in%i,logical(1))]
    if(length(nm)!=1L)stop("Unresolved coefficient assignment")
    if(!is.factor(d[[nm]]))return(nm)
    k <- match(j,f$assign[[nm]])
    lev <- f$xlevels[[nm]]
    if(!identical(f$contrasts[[nm]],"contr.treatment") ||
       length(lev)!=length(f$assign[[nm]])+1L ||
       !all(f$x[,j]==as.numeric(d[[nm]]==lev[k+1L])))
        stop("Unexpected factor contrast")
    paste0(nm,"[",lev[k+1L]," vs ",lev[1L],"]")
}
# Only recognized diagnostic information is written. Never export a subject,
# a covariate-by-event table, cell sizes, residuals or row-level predictions.
do_fit <- function(d,vars,control) {
    notes <- character()
    f <- withCallingHandlers(
        coxph(reformulate(vars,"Surv(days,event)"),data=d,ties="efron",
              na.action=na.fail,x=TRUE,y=TRUE,singular.ok=TRUE,control=control),
        warning=function(w){
            notes <<- c(notes,conditionMessage(w))
            invokeRestart("muffleWarning")
        })
    co <- coef(f)
    stopifnot(identical(colnames(f$x),names(co)),f$n==nrow(d),f$nevent==sum(d$event))
    pos <- match("paa_z",names(co))
    stopifnot(!is.na(pos),all(f$x[,pos]==d$paa_z))
    pat <- "^Loglik converged before variable[[:space:]]+([0-9 ,]+);[[:space:]]*coefficient may be infinite[.][[:space:]]*$"
    recognized <- grepl(pat,notes)
    shown <- sub(pat,"\\1",notes[recognized])
    idx <- as.integer(unlist(strsplit(shown,",",fixed=TRUE)))
    stopifnot(all(idx %in% seq_along(co)))
    alias <- which(!is.finite(co))
    suspect <- sort(unique(c(idx,alias)))
    other <- any(!recognized)
    flag <- if(pos%in%suspect)TRUE else if(other)NA else FALSE
    b <- unname(co[pos])
    se <- unname(sqrt(vcov(f)[pos,pos]))
    hr <- exp(b+c(0,-1,1)*qnorm(.975)*se)
    problem <- !is.finite(se)||se<=0||any(!is.finite(hr)|hr<=0)||
               !all(is.finite(f$loglik))||f$iter>=control$iter.max
    info <- c(if(length(idx))"possible_infinite_coefficient",
              if(length(alias))"aliased_coefficient",
              if(other)"unmapped_warning",
              if(problem)"check_convergence_or_PAA")
    list(paa_col=pos,warning_cols=paste(suspect,collapse="|"),
         warning_terms=paste(vapply(suspect,function(j)column_term(f,d,j),character(1)),collapse=" | "),
         paa_flagged=flag,iterations=f$iter,HR=hr[1],lower=hr[2],upper=hr[3],
         fit_detail=paste(info,collapse=" | "),usable=!(problem||other))
}
