#!/bin/bash
#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:1
#SBATCH --mem=6G
#SBATCH --time=05:00:00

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

# Ensure the evaluation client connects to this job's local vLLM server.
export VLLM_BASE_URL="http://127.0.0.1:8001/v1"

# Start vLLM server
vllm serve "$MODEL" \
  --served-model-name "$MODEL" \
  --host 127.0.0.1 --port 8001 --dtype float16 \
  --quantization bitsandbytes --gpu-memory-utilization 0.8 \
  --max-num-seqs 1 --max-model-len 24000 > vllm_server.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT

until curl -s http://127.0.0.1:8001/v1/models > /dev/null; do
  if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo "vLLM server stopped. Check vllm_server.log"
    exit 1
  fi
  sleep 5
done

# Check progress (takes a while to reach)
echo "vLLM server is ready"

# For debugging purposes, it seemed to reach the vLLM server of someone else. 
echo "VLLM_BASE_URL=$VLLM_BASE_URL"
echo "Models exposed by localhost:8001:"
curl -sS http://127.0.0.1:8001/v1/models
echo


# Run the DRA code prompt
# I asked the lecturer and another group and we need to use retrieval_topk = 3
python total-recall-qa/c5_task_evaluation/run_evalution.py \
    --pipeline generation \
    --generation_method deep_research \
    --deep_research_model search_o1 \
    --model Qwen/Qwen2.5-7B-Instruct \
    --dataset wikidata \
    --subset test \
    --retriever spladepp \
    --devices 0 \
    --index_dir "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/trqa_data/indices/wiki_partial" \
    --corpus_path "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/trqa_data/corpus_wikipedia_en-20251001_rewritten_partial.jsonl" \
    --dataset_file "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/Project/total-recall-qa/dataset/TRQA/wiki2/test/queries_wiki2_test.jsonl" \
    --output_dir "/vol/csedu-nobackup/course/I00041_informationretrieval/users/$USER/Project/output_dra" \
    --retrieval_topk 3 \
    --retrieval_eval_ks 3 10 100 1000 \
    --run deep_research_test \
