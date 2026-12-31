# PsyAge model use

The only pretrained model distributed here is [the synthetic example](demo/spec.json). Its six trees were fitted to 720 simulated records with the demo settings. It demonstrates input coding and inference. The prediction has units of years by construction and has no clinical use.

## Scoring

```bash
mkdir -p outputs
python -m psyage.predict models/demo examples/responses.csv outputs/example_ages.csv
```

The input contains one unique row key called `eid` and 60 original-direction field values as in [responses.csv](../examples/responses.csv). Column order may vary. The loader checks the dictionary, model checksum, median vector, feature count and tree count. It validates response codes, reverses two items and fills at most six missing responses with the supplied development medians. The output contains the input key, estimated age, number of imputed items and model source.

## Fitted study models

The study selected CatBoost configuration 22 by fivefold pooled MAE. The [configuration file](../definitions/selected.json) records the full precision settings. It contains no fitted trees. Both research modes save a local development model after fitting, in `age/model/age.cbm` with `age/model/spec.json`. Each saved model must reproduce its held-out predictions after reloading. The ten scoring refits remain separate from the development model. Their observed out-of-fold scores and calibration coefficients are local outputs. Do not apply the study residual equation to the synthetic model or treat a new subject as an out-of-fold observation.

The molecular age module also saves [separate fitted parameters](../clocks/README.md). Protein imputation requires access to training donors. No participant matrix or donor set is included here.

## Access and distribution

UK Biobank-trained models are excluded from this distribution. Approved users can refit them within their research environment. Follow the applicable project terms and [UK Biobank model guidance](https://community.ukbiobank.ac.uk/hc/en-gb/articles/21922841787293-Use-of-Artificial-Intelligence-AI-applications-and-models) before sharing any study-derived model. A checksum verifies file identity. It cannot establish participant confidentiality. Only load trusted model files.
