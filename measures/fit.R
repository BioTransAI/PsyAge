# Single-marker tests, subsequent outcomes and within-participant comparisons.
args <- commandArgs(TRUE)
script <- sub("^--file=", "", grep("^--file=",commandArgs(FALSE),value=TRUE)[1L])
here <- dirname(normalizePath(gsub("~+~"," ",script,fixed=TRUE),mustWork=TRUE))
source(file.path(here,"regression.R"))
subj <- fread(file=args[1],data.table=FALSE,na.strings=c("","NA"))
tmp <- args[2]; out <- args[3]; cores <- as.integer(args[4])
jobs <- fread(file.path(tmp,"manifest.csv"),colClasses=c(feature="character"),data.table=FALSE)
scales <- c("phq9","gad7","neuroticism","self_health")
stopifnot(!anyDuplicated(subj$eid),all(is.finite(subj$paa_z)),
          max(abs(std(subj$paa)-subj$paa_z))<1e-6, !anyNA(subj[cov_names]))
load_data <- function(r){
  vars <- strsplit(r$vars,"|",fixed=TRUE)[[1]]
  a <- readBin(file.path(tmp,r$file),what="double",n=r$n*length(vars),size=8,endian="little")
  stopifnot(length(a)==r$n*length(vars))
  a <- as.data.frame(matrix(a,nrow=r$n,ncol=length(vars),dimnames=list(NULL,vars)))
  stopifnot(all(a$ix>=1L & a$ix<=nrow(subj)),!anyDuplicated(a$ix),all(a$gap>0))
  a
}
estimate <- function(r,a,label,K){
  if(label%in%c("Restricted","Extended"))a <- a[complete.cases(subj[a$ix,scales]),,drop=FALSE]
  r$extended <- label=="Extended"
  post <- r$family=="post"
  z <- data.frame(feature=r$feature,model=label,n=nrow(a),mean_gap_years=mean(a$gap),K=K,
                  method="",beta=NA_real_,se=NA_real_,OR=NA_real_,lower=NA_real_,upper=NA_real_,
                  p=NA_real_,beta_std=NA_real_,beta_outcome_sd=NA_real_,status="ok",reason="")
  z <- tryCatch({
    if(nrow(a)<3L || !vary(a$x))stop("Insufficient observations or variation")
    d <- subj[a$ix,,drop=FALSE]
    W <- nuisance(d,a,r)
    y <- if(post)a$x else d$paa
    E <- if(post)cbind(paa_z=d$paa_z) else cbind(per_SD=std(a$x))
    if(!vary(y) || ncol(W)+1>=length(y))stop("No variation or residual degrees of freedom")
    linear <- r$model=="linear"
    result <- if(linear)ols(y,W,E) else categorical(y,W,E,r$model)
    if(!is.finite(result$p))stop("Invalid test")
    z$method <- result$method
    z$p <- result$p
    t <- result$tbl
    if(nrow(t)==1L){
      if(linear){
        z$beta_std <- t$beta_std
        z$beta_outcome_sd <- t$beta/sd(y)
        z$beta <- t$beta
      }else z$OR <- exp(t$beta)
      z$se <- t$se
      z$lower <- t$lower
      z$upper <- t$upper
    }
    z
  },error=function(e){
    z$status<-"not_estimated"; z$reason<-conditionMessage(e); z
  })
  z$p_bonf <- pmin(1,K*z$p)
  z$significant <- z$p_bonf<.05
  z
}
one <- function(i){
  r <- jobs[i,]
  a <- load_data(r)
  K <- switch(r$family,physical=86,protein=2923,nmr=251,post=175)
  main <- estimate(r,a,"Main",K)
  threshold <- if(r$family=="post")70 else K
  if(r$reported && isTRUE(main$p*threshold<.05)){
    matched <- lapply(c("Restricted","Extended"),function(b)estimate(r,a,b,K))
    stopifnot(matched[[1]]$n==matched[[2]]$n)
    main <- rbind(main,matched[[1]],matched[[2]])
  }
  main$family <- r$family
  main$reported <- r$reported
  main
}
scale_volume <- function(x){
  # UKB supplies litres. The two later lung volumes are reported in mL.
  ix <- x$feature%in%c("3062","3063")
  for(v in c("beta","lower","upper","se"))x[[v]][ix] <- x[[v]][ix]*1000
  x
}
run <- function(ids,fn){
  res <- parallel::mclapply(ids,fn,mc.cores=cores,mc.set.seed=FALSE)
  if(!all(vapply(res,is.data.frame,logical(1))))stop("A measurement worker failed")
  rbindlist(res)
}
tests <- run(seq_len(nrow(jobs)),one)
if(any(!tests$reported)){
  parent <- tests[family=="post" & model=="Main"]
  stopifnot(nrow(parent)==175L)
  fwrite(parent[,.(feature,reported,n,method,status,reason)],file.path(out,"parent_screen_qc.csv"))
}
for(key in c("physical","protein","nmr","post")){
  tab <- as.data.frame(tests[family==key & reported==TRUE])
  if(key=="post"){
    tab$p_bonf_70 <- pmin(1,70*tab$p)
    tab <- scale_volume(tab)
  }
  fwrite(tab[tab$model=="Main",],file.path(out,paste0(key,".csv")))
  file <- switch(key,physical="T04",protein="T05",nmr="T06",post="T09")
  fwrite(tab,file.path(out,paste0(file,".csv")))
}
pairs <- fread(file.path(here,"../definitions/paired.csv"),data.table=FALSE,colClasses="character")
pair <- function(i){
  a <- pairs[i,]
  pre <- load_data(jobs[jobs$family=="physical" & jobs$feature==a$pre_feature,])
  row <- jobs[jobs$family=="post" & jobs$feature==a$feature,]
  post <- load_data(row)
  post <- post[post$ix%in%pre$ix,,drop=FALSE]
  pre <- pre[match(post$ix,pre$ix),,drop=FALSE]
  stopifnot(identical(post$ix,pre$ix),("adj_height"%in%names(post))==as.logical(a$height_adjusted))
  post$adj_interval_pre <- pre$gap
  before <- estimate(row,post,"Intervals",22)
  post$adj_earlier <- pre$x
  after <- estimate(row,post,"Intervals plus earlier value",22)
  z <- rbind(before,after)
  z$pre_feature <- a$pre_feature
  z$mean_gap_before <- mean(pre$gap)
  z$paired_r <- if(nrow(pre)>1)cor(pre$x,post$x) else NA_real_
  scale_volume(z)
}
fwrite(run(seq_len(nrow(pairs)),pair),file.path(out,"T10.csv"))
