## 1D Regression

First setup the data path and output path in `utils.paths.py`.

---
### Training
```
python gp.py --kernel=rbf --expname=test --expid=1 --model=fnp
```
The config of hyperparameters of each model is saved in `configs/gp`. If training for the first time, evaluation data will be generated and saved in `{output_path}/evalsets/gp`. Model weights and logs are saved in `{output_path}/results/gp/{model}/{expid}`.

Note that if you change something that affects the evaulation set you would need to delete the file saved in the `evalsets` directory to actually generate a new evaulation set. 



### Evaluation

Evaluation is run as part of training but in order perform evluation on a pre-trained model run:
```
python gp.py --mode=eval --expname=test --expid=1 --model=fnp
```
Note that you have to specify `{expname}` and `{expid}` correctly so the model can load weights from `{output_path}/results/gp/{expname}/{kernel}{model}/{expid}` to evaluate.

Alternatively you can specify a checkpoint file with the flag `--ckptfile`.

You can also evaluate on a different evaluation set then the one generated/used in training using the flag `--evalfile`.

### Plotting 
Plotting is performed as part of evaluation, but in order to perform only plotting, run:
```
python gp.py --mode=plot --expname=test --expid=1 --model=fnp
```




## CelebA Image Completion
---

### Prepare data
Download [img_align_celeba.zip](https://drive.google.com/drive/folders/0B7EVK8r0v71pTUZsaXdaSnZBZzg) and unzip. Download [list_eval_partitions.txt](https://drive.google.com/drive/folders/0B7EVK8r0v71pdjI3dmwtNm5jRkE) and [identity_CelebA.txt](https://drive.google.com/drive/folders/0B7EVK8r0v71pOC0wOVZlQnFfaGs). Place downloaded files in `{datasets_path}/celeba` folder. Run `python data/celeba.py` to preprocess the data.

### Training
```
python celeba.py --mode=train --expid=default --model=fnp
```

### Evaluation
```
python celeba.py --mode=eval --expid=default --model=fnp
```
If evaluating for the first time, evaluation data will be generated and saved in `{output_path}/evalsets/celeba`.

## EMNIST Image Completion
---

### Training
```
python emnist.py --mode=train --expid=default --model=fnp
```
If training for the first time, EMNIST training data will automatically downloaded and saved in `{datasets_path}/emnist`.

### Evaluation
```
python emnist.py --mode=evaluate_all_metrics --expid=default --model=fnp
```
If evaluating for the first time, evaluation data will be generated and saved in `{output_path}/evalsets/emnist`.