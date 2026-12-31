cov_names <- c("age","sex","ethnicity","town_index","education","income","employment","smoking","alcohol","bmi","physical_activity","region")
atomic <- function(dest,writer){
    tmp <- tempfile(".part-",tmpdir=dirname(dest))
    on.exit(unlink(tmp))
    writer(tmp)
    if(!file.rename(tmp,dest)) stop("Cannot publish ",basename(dest))
}
emit <- function(d,name){
    stopifnot(!"eid"%in%names(d))
    atomic(file.path(out,paste0(name,".csv")),function(f)fwrite(d,f,na="",nThread=1L))
}
readtab <- function(file,cols){
    x <- fread(file=file,encoding="UTF-8",colClasses="character",
               na.strings=c("","NA","NaN","NaT","nan","<NA>"),showProgress=FALSE,nThread=1L)
    if(anyDuplicated(names(x))||length(setdiff(cols,names(x)))) stop("Invalid columns in ",basename(file))
    x[,..cols]
}
num <- function(d,cols){
    for(k in cols){
        z <- as.numeric(d[[k]])
        if(any(!is.na(d[[k]])&!is.finite(z))) stop("Non-numeric ",k)
        set(d,j=k,value=z)
    }
}
day <- function(x,strict=TRUE){
    u <- unique(x)
    y <- as.Date(u,format="%Y-%m-%d")
    bad <- !is.na(u)&(is.na(y)|format(y,"%Y-%m-%d")!=u|y<=as.Date("1900-01-01"))
    if(strict && any(bad))stop("Invalid date")
    y[bad] <- NA
    as.integer(y)[match(x,u)]
}
fill_cov <- function(d){
    z <- copy(d)
    for(k in setdiff(cov_names,c("age","sex","town_index","bmi")))set(z,j=k,value=factor(z[[k]]))
    z
}
keep_terms <- function(d,vars)vars[vapply(vars,function(v)uniqueN(d[[v]])>1L,logical(1))]
