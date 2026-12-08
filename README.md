# WMLFusion
WMLFusion is a method for mutil-model image fusion.
## Reproduction
### Datasets
We use the following datasets. Please organize the files following the directory structure of the MSRS folder under data.
- **MSRS**: [Download here](https://github.com/Linfeng-Tang/MSRS)
- **M3FD**: [Download here](https://github.com/JinyuanLiu-CV/TarDAL)  
- **FMB**: [Download here](https://github.com/JinyuanLiu-CV/SegMiF) 
- **Harvard**: [Download here](https://www.med.harvard.edu/AANLIB/home.html)
### Requirements
- Python 3.9.12
- PyTorch 2.0.1
- CUDA 12.2
- mamba_ssm 2.0.4
- The others please refer to requirements.txt
### Usage
#### 1)Train
```train
python train.py
```
#### 2)Test with pretrained weights
```test
python test.py
```
#### 3)Evaluate metrics
```test_metric
python test_metric.py
```
