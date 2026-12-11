# ec500_final_project_team1
Instructions are model specific. See the models_to_baseline for the three large models (s2m2, foundation stereo, and stereo anywhere) and see small_models for the two smaller models (fast foundation stereo, Lite Any Stereo v2).

Middlebury Dataset Download Instructions:

On a linux machine, run the follopwing bash commands
______
mkdir -p data/middlebury2021 && cd data/middlebury2021

wget https://vision.middlebury.edu/stereo/data/scenes2021/zip/all.zip   # 403.7 MiB

unzip -q all.zip && cd ../..

find data/middlebury2021 -name calib.txt | wc -l   # expect 24
______
Middlebury dataset is large and cannot be stored on github. 

For guides on how to run the three models in our project, including how to download the Middlebury 2021 Dataset and how to quantize Lite Any Stereo v2, see the quantization and tutorials folder!

Otherwise you can see the three models directly as cloned from their respective github pages.

S2M2: https://github.com/junhong-3dv/s2m2

Stereo Anywhere: https://github.com/bartn8/stereoanywhere 

Foundation Stereo: https://github.com/NVlabs/FoundationStereo
