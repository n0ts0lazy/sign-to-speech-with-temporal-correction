# sign to speech with temporal correction
 Machine Learning based Sign to Speech system with temporal correction of phrases  

Also here is a simple pip install dependecy line you can copy paste in your terminal  

> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124  
> pip install onnxruntime-gpu opencv-python tqdm pandas numpy matplotlib scikit-learn  

Note: If you are running the code through Jupyter then please install Jupyter as well along with kernel using  
> pip install jupyter ipykernel  

Make sure to enable kernel if you are running the notebook for data visualization of trainingset using this command  
> python -m ipykernel install --user --name=venv --display-name "Project Env"  

Training data:   
**ASL Sign Language** (Labelled Data for training): [Available Here](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)  
**WLASL** (Labelled for Training-Video):[Available Here](https://github.com/dxli94/WLASL)  

Also a great thanks to my team members who were open to collaboration while I could not provide the repo access to members due to personal Github account limitations   
This repository will remain public for anyone to access.  
If anyone needs help configuring the repository for future research feel free to reach any of the team members  
**Arnab** (Owner of repository): arnabsarkar2000[at]gmail[dot]com  
**Dharun**: dhrn0625[at]gmail[dot]com  
**Lalith**: lalithakilesh023[at]gmail[dot]com  
**Sanjay**: b[dot]sanjaykumar2000[at]gmail[dot]com  

## V1-optimized model improvements

Both versions were retrained. The paper-match checkpoints came closest to the published training peaks among saved checkpoints. The optimized checkpoints had the highest validation accuracy. Each row compares the same metric on the same examples.

| Model and metric | [Paper-match](https://github.com/n0ts0lazy/sign-to-speech-with-temporal-correction/releases/download/v1.0-optimized/paper_version.zip) | [Optimized](https://github.com/n0ts0lazy/sign-to-speech-with-temporal-correction/releases/download/v1.0-optimized/optimized_version.zip) | Gain in percentage points |
| --- | ---: | ---: | ---: |
| [ResNet-18 validation accuracy](results/windows/resnet_selection.json) | 99.98% | 100.00% | +0.02 |
| [MViT-v2-S test top-1](results/windows/mvit_full_20261212_231420/test_evaluation/metrics.csv) | 32.97% | 35.82% | +2.85 |
| MViT-v2-S test top-5 | 66.05% | 68.69% | +2.64 |
| MViT-v2-S test macro F1 | 24.23% | 27.68% | +3.46 |

MViT recognized 82 more clips on the first guess (1,031 vs. 949 of 2,878). The official test split includes 156 clips with identical transcoded content in training. On the [2,694 clips without exact video matches in training or validation](results/windows/mvit_full_20261212_231420/test_evaluation/metrics.csv), top-1 rose from 34.37% to 37.53%. Gains use unrounded scores.
