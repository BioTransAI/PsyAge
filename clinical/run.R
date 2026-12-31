#!/usr/bin/env Rscript
# Supplementary Tables 12 and 13. Run the complete scoring cohort without
# recomputing the scale of PAA in any follow-up sample.
Sys.umask("0077")
Sys.setenv(LANGUAGE="en",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
suppressPackageStartupMessages({library(data.table);library(survival)})
setDTthreads(1L)
options(warn=1L,stringsAsFactors=FALSE)
args <- commandArgs(TRUE)
if (!(length(args)==3L || (length(args)==4L && args[4]=="--demo"))) {
  stop("Usage: Rscript clinical/run.R COHORT.csv EVENTS.csv OUTDIR [--demo]")
}
demo <- length(args)==4L
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE),value=TRUE)[1L])
if(!file.exists(script))script <- gsub("~+~"," ",script,fixed=TRUE)
here <- dirname(normalizePath(script,mustWork=TRUE))
module <- function(name)source(file.path(here,paste0(name,".R")),encoding="UTF-8")
module("utils")
out <- args[3]
if(dir.exists(out) && length(list.files(out)))stop("Choose an empty output directory")
if(!dir.exists(out) && !dir.create(out,recursive=TRUE))stop("Cannot create output directory")

# The study used a complete, harmonised covariate panel.
base <- c(cov_names,"paa_z")
scales <- c("phq9","gad7","neuroticism","self_health")
a <- readtab(args[1],c("eid",base,"paa","mhq_date","illness",scales))
setnames(a,"illness","q20528")
num(a,c("age","sex","town_index","bmi","paa_z","paa","q20528",scales))
a[q20528==-818,q20528:=NA_real_]
a[,mhq_date:=day(mhq_date)]
stopifnot(nrow(a)>1,!anyNA(a$eid),!anyDuplicated(a$eid),!anyNA(a$mhq_date),
          all(grepl("^[0-9]+$",a$eid)),all(a$sex%in%0:1),all(a$age>0 & a$age<=120),
          !anyNA(a[,..base]),is.finite(sd(a$paa)),sd(a$paa)>0,
          max(abs(a$paa_z-a$paa/sd(a$paa)))<1e-5,abs(mean(a$paa_z))<1e-5)
allowed <- list(q20528=0:2,phq9=0:27,gad7=0:21,neuroticism=0:12,self_health=1:4)
for(k in names(allowed))stopifnot(all(is.na(a[[k]]) | a[[k]]%in%allowed[[k]]))
screen <- fread(file.path(here,"conditions.csv"),encoding="UTF-8")
codes <- fread(file.path(here,"icd10.csv"))
stopifnot(identical(screen$condition_id,sprintf("LTC%02d",1:49)),
          identical(which(!is.na(screen$sex_limit)),41:42),
          all(screen$sex_limit[41:42]==c(1,0)),
          nrow(codes)==2015L,uniqueN(codes$icd10)==2002L,!anyDuplicated(codes),
          all(codes[order(condition_id),.N,by=condition_id]$N==screen$code_count),
          setequal(codes$condition_id,screen$condition_id),
          all(codes[icd10%in%c("G590","G632"),condition_id]=="LTC32"))

ev <- readtab(args[2],c("eid","type","instance","array","icd10","record_date",
                        "death_date","death_date2","loss_date","loss_reason"))
stopifnot(all(ev$type%in%c("registry","inpatient")),all(ev$eid%in%a$eid))
reg <- ev[type=="registry"]
stopifnot(!anyDuplicated(reg$eid),setequal(reg$eid,a$eid),
          all(is.na(reg$icd10)),all(is.na(reg$record_date)))
reg <- reg[match(a$eid,eid)]
reg[,valid:=TRUE]
for(k in c("death_date","death_date2","loss_date")){
    dt <- day(reg[[k]],strict=FALSE)
    reg[!is.na(reg[[k]]) & is.na(dt),valid:=FALSE]
    set(reg,j=k,value=dt)
}
reg[,valid:=valid & (is.na(death_date)|is.na(death_date2)|death_date==death_date2)&
              (is.na(loss_reason)|!is.na(loss_date))]
a[,death_ok:=reg$valid]
a[,death_date:=fcoalesce(reg$death_date,reg$death_date2)]
a[,loss_date:=reg$loss_date]
a[,hstop:=pmin(day("2022-05-31"),death_date,loss_date,na.rm=TRUE)]
rm(reg)

# One code and date per field 41270/41280 instance-array pair. Unresolved
# pairings invalidate hospital linkage, even if the orphan date is remote.
dx <- ev[type=="inpatient"]
rm(ev)
stopifnot(all(is.na(dx$death_date)&is.na(dx$death_date2)&is.na(dx$loss_date)&is.na(dx$loss_reason)))
num(dx,c("instance","array"))
for(k in c("instance","array"))stopifnot(all(dx[[k]]>=0 & dx[[k]]==floor(dx[[k]])))
stopifnot(!anyDuplicated(dx,by=c("eid","instance","array")))
dx[,ix:=match(eid,a$eid)]
dx[,icd10:=toupper(gsub("[[:space:]]+","",icd10))]
dx[,valid:=!is.na(icd10)&grepl("^[A-Z][0-9]{2}([.]?[A-Z0-9]+)?$",icd10)]
orphans <- dx[!valid & (!is.na(icd10)|!is.na(record_date)),unique(ix)]
a[,hosp_ok:=death_ok & !seq_len(.N)%in%orphans]
a[,eligible:=hosp_ok & hstop>mhq_date]
dx <- dx[valid==TRUE,.(ix,icd10=gsub(".","",icd10,fixed=TRUE),dt=day(record_date,strict=FALSE))]
dx <- merge(dx,codes,by="icd10",allow.cartesian=TRUE)
dx[,sx:=screen$sex_limit[match(condition_id,screen$condition_id)]]
dx <- dx[is.na(sx)|sx==a$sex[ix]]
h <- dx[,.(dt=if(all(is.na(dt)))NA_integer_ else min(dt,na.rm=TRUE),undated=anyNA(dt)),
        by=.(ix,condition_id)]
rm(dx)
module("diagnostics")
module("hospital")
module("mortality")
emit(data.table(mode=if(demo)"synthetic" else "research",n_scored=nrow(a),
     inpatient_eligible=sum(a$eligible),inpatient_conditions=K,
     mortality_eligible=followup$n[1],R_version=as.character(getRversion()),
     survival_version=as.character(packageVersion("survival")),
     data_table_version=as.character(packageVersion("data.table"))),"analysis_info")
