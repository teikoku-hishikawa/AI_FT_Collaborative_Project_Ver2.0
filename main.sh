#!/bin/bash

echo "===== Merge Start ====="
paramdates=(20260319 20260324)
for paramdate in "${paramdates[@]}"
do
    echo "===== paramdate: $paramdate ====="
    # 1つ目
    echo ">>> Model 1 Start"
    MergePath=$(python utils/lora_Merge.py --paramdate "$paramdate" | tee /dev/stderr | tail -n 1)

    # 2つ目
    model_name=$(basename "$MergePath")
    model_name=${model_name#Merged-}
    OutPath="${MergePath}/${model_name}-f16.gguf"
    python llama.cpp/convert_hf_to_gguf.py "$MergePath" --outfile "$OutPath" --outtype f16
done

echo "===== All Done ====="