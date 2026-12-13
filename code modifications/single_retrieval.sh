#!/bin/bash
#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=08:00:00

#This stops if a command fails
set -e

source ~/.bashrc

cd "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/Project"


# If it does not work, the venv can be the reason, in that case contact Kim 
source .venv-trqa-cu130/bin/activate

export TMPDIR=$HOME/tmp

echo "Running as user: $USER"
echo "HF_HOME=$HF_HOME"
echo "Java path: $(which java)"
echo "Python path: $(which python)" #Check if you have all the right versions before running

MODEL="Qwen/Qwen2.5-7B-Instruct"

vllm serve "$MODEL" \
  --host 127.0.0.1 --port 8000 --dtype float16 \
  --quantization bitsandbytes --gpu-memory-utilization 0.8 \
  --max-num-seqs 1 --max-model-len 24000 > vllm_server.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

until curl -s http://127.0.0.1:8000/v1/models > /dev/null; do
  if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo "vLLM server stopped. Check vllm_server.log"
    exit 1
  fi
  sleep 5
done

echo "vLLM server is ready"

python total-recall-qa/c5_task_evaluation/run_evalution.py \
    --pipeline generation \
    --generation_method single_retrieval \
    --model Qwen/Qwen2.5-7B-Instruct \
    --dataset wikidata \
    --subset test \
    --retriever spladepp \
    --retrieval_topk 50 \
    --devices 0 \
    --index_dir "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/trqa_data/indices/wiki_partial" \
    --corpus_path "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/trqa_data/corpus_wikipedia_en-20251001_rewritten_partial.jsonl" \
    --dataset_file "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/Project/total-recall-qa/dataset/TRQA/wiki2/test/queries_wiki2_test.jsonl" \
    --output_dir "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/Project/output_single_retriever" \
    --run single_step_run \
