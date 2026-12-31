options(stringsAsFactors=FALSE)
suppressPackageStartupMessages(library(data.table))
setDTthreads(1L)
cov_names <- c("age","sex","ethnicity","town_index","education","income","employment","smoking","alcohol","bmi","physical_activity","region")
fill_cov <- function(d,omit=character()){
  a <- copy(d)
  for (v in setdiff(cov_names,omit)) {
    x <- a[[v]]
    if(is.null(x)) stop("Missing covariate ",v)
    if(v %in% c("sex","age")) {
      if(anyNA(x)) stop("Missing age or sex")
      next
    }
    if(v %in% c("town_index","bmi","income","physical_activity","alcohol")){
      if(is.factor(x)) x <- as.character(x)
      y <- as.numeric(x)
      if(any(!is.na(x)&!is.finite(y))) stop("Invalid numeric covariate ",v)
      if(!any(is.finite(y)))stop("No observed reference in ",v)
      if(v %in% c("town_index","bmi")){
        if(anyNA(y))y[is.na(y)] <- median(y,na.rm=TRUE)
        a[[v]] <- y
      }else{
        if(anyNA(y))y[is.na(y)] <- quantile(y,0.5,type=1,na.rm=TRUE,names=FALSE)
        a[[v]] <- factor(y)
      }
    }else{
      y <- as.character(x)
      y[is.na(y)|!nzchar(trimws(y))] <- "Missing"
      a[[v]] <- factor(y)
    }
  }
  a
}
vary <- function(x)length(x)>1L && any(x!=x[1])
std <- function(x)(x-mean(x))/sd(x)
nuisance <- function(d,a,r){
  omit <- character()
  if(r$family!="post")d$age <- a$measure_age
  nc <- setdiff(cov_names,omit)
  d <- fill_cov(d[,nc,drop=FALSE],omit)
  extra <- grep("^(adj_|cat_)",names(a),value=TRUE)
  for(k in extra)if(startsWith(k,"cat_"))a[[k]] <- factor(a[[k]])
  if(isTRUE(r$extended)){
    extra_data <- subj[a$ix,scales,drop=FALSE]
    extra_data$self_health <- factor(extra_data$self_health)
    d <- cbind(d,extra_data)
  }
  d <- cbind(a[c("gap",extra)],d)
  d <- d[,vapply(d,vary,logical(1L)),drop=FALSE]
  for(k in names(d))if(is.numeric(d[[k]]))d[[k]] <- std(d[[k]])
  w <- if(ncol(d))model.matrix(~.,data=d) else matrix(1,nrow(d),1L,dimnames=list(NULL,"(Intercept)"))
  q <- qr(w,tol=1e-8)
  w[,q$pivot[seq_len(q$rank)],drop=FALSE]
}
ols <- function(y,W,E){
  # Partialling out nuisance regressors gives exactly the full-model
  # coefficients. HC3 needs full leverage including all nuisance terms.
  q <- qr(W,tol=1e-8)
  z <- qr.resid(q,E)
  v <- qr.resid(q,y)
  qz <- qr(z,tol=1e-8)
  if(qz$rank<ncol(E)||any(colSums(z^2)<1e-12*pmax(1,colSums(E^2))))stop("collinear exposure")
  df <- length(y)-q$rank-qz$rank
  if(df<1L)stop("no residual df")
  b <- as.numeric(qr.coef(qz,v))
  u <- as.numeric(qr.resid(qz,v))
  h <- rowSums(qr.Q(q)^2)+rowSums(qr.Q(qz)^2)
  if(any(h>=1-1e-10))stop("HC3 undefined for leverage one")
  V <- crossprod((z %*% solve(crossprod(z)))*(u/(1-h)))
  se <- sqrt(diag(V)); k <- length(b)
  stat <- drop(crossprod(b,solve(V,b)))/k
  p <- pf(stat,k,df,lower.tail=FALSE)
  ci <- qt(.975,df)*se
  list(method="OLS_HC3",test="Wald_F",p=p,df=k,r2=1-sum(u^2)/sum(v^2),
       tbl=data.frame(term=colnames(E),beta=b,se=se,lower=b-ci,upper=b+ci,
                      beta_std=b*apply(E,2,sd)/sd(y),scale="beta"))
}
categorical <- function(y,W,E,type){
  lev <- sort(unique(y))
  y <- factor(y,levels=lev)
  if(qr(cbind(W,E))$rank==ncol(W))stop("collinear PAA")
  if(length(lev)==2L){
    fit <- glm.fit(cbind(W,E),as.numeric(y)-1,family=binomial())
    j <- ncol(W)+1L
    b <- fit$coefficients[j]; se <- sqrt(diag(chol2inv(qr.R(fit$qr)))[match(j,fit$qr$pivot)])
    p <- 2*pnorm(-abs(b/se))
    term <- paste(lev[2],"vs",lev[1]);method <- "binary_logit";test <- "Wald_z";k <- 1L
  } else{
    F <- data.frame(y=y,PAA=as.numeric(E),W[,-1,drop=FALSE],check.names=TRUE)
    if(type=="ordinal"){
      fit <- tryCatch(MASS::polr(y~.,data=F,Hess=TRUE,method="logistic",model=FALSE,control=list(maxit=300)),
                      error=function(e)NULL)
      if(!is.null(fit)){
        b <- coef(fit)["PAA"];se <- tryCatch(sqrt(vcov(fit)["PAA","PAA"]),error=function(e)NA_real_)
      }
      if(!is.null(fit)&&all(is.finite(c(b,se)))&&se>0){
        p <- 2*pnorm(-abs(b/se));term <- "higher category";method <- "ordinal_logit";test <- "Wald_z";k <- 1L
      } else stop("Ordinal regression did not converge")
    }
    if(type=="nominal"){
      fit <- nnet::multinom(y~.,data=F,trace=FALSE,maxit=400,MaxNWts=100000)
      fit0 <- nnet::multinom(y~.-PAA,data=F,trace=FALSE,maxit=400,MaxNWts=100000)
      k <- length(lev)-1L
      p <- pchisq(max(0,fit0$deviance-fit$deviance),k,lower.tail=FALSE)
      b <- coef(fit)[,"PAA"];se <- summary(fit)$standard.errors[,"PAA"]
      term <- paste(lev[-1],"vs",lev[1]);method <- "multinomial_logit";test <- "LRT"
    }
  }
  list(method=method,test=test,p=p,df=k,r2=NA_real_,
       tbl=data.frame(term=term,beta=as.numeric(b),se=as.numeric(se),lower=exp(b-1.959964*se),
                      upper=exp(b+1.959964*se),beta_std=NA_real_,scale="OR"))
}
