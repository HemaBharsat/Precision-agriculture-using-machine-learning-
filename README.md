# Crop classification • What do weather and pH add?

Can nitrogen, phosphorus and potassium alone distinguish 22 crops? I compared two Gaussian naïve Bayes models on the same 2,200 rows. Adding temperature, humidity, pH and rainfall reduced errors from **807 to 11**.

## Reproduce the experiment

Run from the repository root with Python 3.10 or later. The benchmark uses the standard library and reads the checked-in CSV directly.

```sh
python benchmark.py
python -m unittest -v test_benchmark
```

| Model | Correct out of 2,200 | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Most common training label | 100 | 4.55% | 0.0040 |
| Gaussian NB with N, P and K | 1,393 | 63.32% | 0.6293 |
| Gaussian NB with all seven features | 2,189 | 99.50% | 0.9950 |

[Benchmark code](benchmark.py) · [Regression tests](test_benchmark.py) · [Dataset](Data/crop_recommendation.csv) · [Original dataset listing](https://www.kaggle.com/datasets/siddharthss/crop-recommendation-dataset)

## Where the classifier fails

| Actual crop | Predicted crop | Rows |
|---|---|---:|
| Rice | Jute | 8 |
| Jute | Rice | 2 |
| Maize | Cotton | 1 |

Rice and jute account for 10 of the 11 mistakes. I would collect more examples from fields where both crops grow before recommending either crop to a farmer.

## How to interpret the results

- Five stratified folds use seed 42. Each row is evaluated once. Priors, means and variances are estimated on the remaining four folds. Exact duplicate feature vectors are rejected.
- Each crop has 100 examples. Ties for the most common class are broken alphabetically. Macro F1 gives each crop equal weight.
- The feature comparison measures the four added inputs together. It cannot isolate the effect of rainfall alone.
- The CSV lacks farm identifiers and collection dates. Random splits can overstate generalization across locations and seasons. These scores measure label prediction on this dataset. They provide no evidence about yields or profit.

## Original project

The earlier [voting ensemble](crop_model.py) and [batch prediction script](finalcode.py) are separate experiments. The table above comes entirely from the new benchmark. The benchmark does not load the serialized model.

[Original exploration](image.png) · [Original model output](image-1.png) · [Batch predictions](image-2.png) · [Output example](image-3.png)
