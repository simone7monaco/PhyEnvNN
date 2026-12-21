# Source packages used to reconstruct the manuscript phylogeny.
options(warn = 2)

packages <- data.frame(
  name = c("ftolr", "taxastand", "pteridocat"),
  version = c("1.10.0", "2.0.0.9000", "1.2.0"),
  repository = c("fernphy/ftolr", "joelnitta/taxastand", "fernphy/pteridocat"),
  commit = c(
    "40e30b0053b9dc956c7a54a301b5bcc6ecc21243",
    "ec0f29c23acc2ef0516fb0effd5ffad750e155a4",
    "5e679018d116e22b56f150920733afbb5d479e21"
  )
)

library_path <- .libPaths()[1]
urls <- sprintf("https://github.com/%s/archive/%s.tar.gz", packages$repository, packages$commit)
# Repository archives can include development-only R startup profiles.
Sys.setenv(R_PROFILE_USER = tempfile())
install.packages(urls, lib = library_path, repos = NULL, type = "source")

for (i in seq_len(nrow(packages))) {
  installed <- packageVersion(packages$name[i], lib.loc = library_path)
  stopifnot(installed == package_version(packages$version[i]))
}
stopifnot(as.character(ftolr::ft_data_ver()) == "1.10.0")
