# Functional enrichment

This module reproduces the over-representation tests in Fig. 2d, Supplementary Table 7 and Supplementary Data 1. It works on marker-level summaries and assay annotations. Run commands from the repository root using the project's Python environment.

## Quick test

```bash
python enrichment/run.py - outputs/demo_ora --demo
python -m unittest enrichment.test_enrichment
```

The example takes a few seconds on a CPU. The dash occupies an unused input argument. The synthetic example is independent of the marker demonstration elsewhere in this repository. It generates 2,923 fictitious protein assay IDs and 251 fictitious NMR assay IDs in memory. Every thirteenth assay has a small P value, effect signs alternate, and one protein is unestimable. Each of the 18 libraries has four arbitrary sets including one with zero overlap. No individual data, study coefficients or biological annotations are used in the demo. The expected outputs contain 72 tests and 24 table rows. The unit tests verify a tail probability by enumeration of combinations, the three correction families, direction counts, the significance boundary and malformed input handling.

## Study analysis

```bash
python enrichment/run.py inputs/markers outputs/ora --annotations inputs/annotations
```

Replace these relative example paths with folders in the approved analysis environment. Keep the output directory separate from the inputs.

- Supply one row per assay from the **main** models in `protein.csv` and `nmr.csv`. Required columns are `feature` (assay key or NMR field ID as in the crosswalk), `status` (`ok` for estimable fits), `n`, `beta`, `p`, `p_bonf` and `K`. Retain unestimable rows in the family. Use unrounded P values. Only `ok` rows contribute to the foreground.
- Place the two tables from **Supplementary Data 1** in the annotations folder. From `mapping.csv` the script reads only `platform`, `feature`, `entity`, `mapping`, `chebi` and `included_*`. From `results.csv.gz` it reads only `platform`, `library`, `term_id`, `term` and `background_fields`. These columns can also be provided on their own. The read excludes all prior selections, overlaps, directions, coefficients and P values.
- The two input checksums cover only the specified columns, sorted by identifier. They fix the background and term definitions to the supplementary release. This approach supports an exact reanalysis of the measured panel. For a changed assay panel or different estimability, derive a new projection from the source libraries before applying the tests. A removed marker can change set eligibility as well as the denominator.

## Annotation provenance

The original analysis projected human annotations onto measured, uniquely mapped, estimable assays **before** applying the minimum set size. The `included_*` flags retain assays that belong only to sets too small for testing. Combining the fields in the surviving sets would lose these assays and bias the denominator. The code verifies the projection and the uniqueness and estimability of its members before testing.

**Proteins.** The mapping used [HGNC](https://www.genenames.org/download/) approved symbols, unambiguous former symbols and curated [UniProt](https://www.uniprot.org/) matches against the [Olink assay list](https://biobank.ndph.ox.ac.uk/ukb/ukb/auxdata/olink_assay.dat). Multi-target assays were kept intact and unresolved entries were excluded from enrichment. The six libraries are GO biological process, molecular function and cellular component, Reactome, KEGG and WikiPathways.

- [Gene Ontology release of 19 May 2026](https://doi.org/10.5281/zenodo.20420320), © 2026 Gene Ontology Consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Human annotations excluded negation and no-data evidence. The relations retained were `involved_in` for BP, `enables` and `contributes_to` for MF, and `located_in`, `part_of`, `is_active_in` and `colocalizes_with` for CC. Membership was propagated along same-aspect `is_a` and `part_of` edges, excluding roots.
- [Reactome v98](https://reactome.org/download/98/) human pathways used HGNC identifiers from 18 December 2026 and [ChEBI](https://www.ebi.ac.uk/chebi/) release 258. The human [KEGG](https://www.kegg.jp/) and [WikiPathways](https://data.wikipathways.org/) sets used Entrez mappings, with the latter drawn from the 11 December 2026 release.

**NMR.** The 12 libraries comprise Reactome, KEGG, WikiPathways, SMPDB, SMPDB drug sets, RaMP, PathBank, Lipidomics, HMDB blood signatures, chemical classes, LIPID MAPS and NMR assay groups. Reactome used the ChEBI-mapped alanine assay 20281. Other resources used 23460 where mapped. Both remained in single-marker testing. Grouping the 107 non-derived assays into 32 tested sets used [ukbnmr](https://cran.r-project.org/package=ukbnmr) 3.4 metadata. Other mappings used [MetaboAnalyst](https://www.metaboanalyst.ca/) compound sets, WikiPathways cross-references and [LIPID MAPS](https://www.lipidmaps.org/) identifiers. The PathBank subset overlaps RaMP and several annotations share members.

The source databases retain their own terms. This repository distributes no third-party pathway collections. Obtain annotation inputs from the accompanying supplement subject to applicable reuse conditions, including the [KEGG terms](https://www.kegg.jp/kegg/legal.html) and [HMDB terms](https://www.hmdb.ca/citing). The software licence covers the code only.

## Tests and outputs

Pool hits of either sign with unrounded `p × K < 0.05`. The original single-marker denominators are 2,923 and 251. For each library, test all sets with at least three proteins or two NMR measures and fewer members than the background. The upper hypergeometric tail includes the observed overlap. If the overlap is zero, P equals one. Expected overlap is set size times foreground size divided by background size. The ratio of observed to expected overlap gives fold enrichment. Positive and negative counts describe the associations of overlapping assays with PAA. They do not measure pathway activity. The smallest three P values per library are checked by one-sided Fisher exact tests.

| Output | Contents |
| --- | --- |
| `results.csv.gz` | Complete term-level results, overlapping fields and symbols, direction counts, raw P and Bonferroni corrections within library, across platform and globally. The study projection has 10,308 protein and 913 NMR tests. |
| `coverage.csv` | Background size, selected markers, number of eligible terms and number passing correction for each tested library. |
| `mapping.csv` | Assay-level crosswalk with selection recomputed from the supplied marker models. |
| `T07.csv` | All GO biological processes and NMR groups, plus terms passing within-library correction elsewhere. The Fig. 2d terms are GO biological processes with `p_bonf < 0.05`. |
