import os
import torch
import transformers
from openai import OpenAI


# Define the custom stopping criterion
class StopOnSequence(transformers.StoppingCriteria):
    def __init__(self, target_sequences, tokenizer):
        # Encode the string so we have the exact token-IDs pattern
        self.target_ids = [tokenizer.encode(target_sequence, add_special_tokens=False) for target_sequence in
                           target_sequences]
        self.target_lengths = [len(target_id) for target_id in self.target_ids]
        self._tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        # Make sure the target IDs are on the same device
        targets = [torch.as_tensor(target_id, device=input_ids.device) for target_id in self.target_ids]

        if input_ids.shape[1] < min(self.target_lengths):
            return False

        # Compare the tail of input_ids with our target_ids
        for i, target in enumerate(targets):
            if torch.equal(input_ids[0, -self.target_lengths[i]:], target):
                return True

        return False


class LLMGenerator_api:
    def __init__(self, generation_model):
        self.generator_model = generation_model
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENAI_API_KEY"))

    def generate(self, messages, temperature=0.0):
        completion = self.client.chat.completions.create(
            model=self.generator_model,
            messages=messages
        )
        output_text = completion.choices[0].message.content
        output_tokens = None

        return output_text, output_tokens


class LLMGenerator_hf_local:
    def __init__(self, generation_model, generation_tokenizer, device, args):
        self.generator = generation_model
        self.tokenizer = generation_tokenizer
        self.device = device
        self.args = args

        # ReSearch, SearchR1, StepSearch
        self.curr_eos = [151645, 151643]  # for Qwen2.5 series models
        rar_sequences = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
        rar_answer_sequences = ["</answer>", " </answer>", "</answer>\n", " </answer>\n", "</answer>\n\n",
                                " </answer>\n\n"]
        self.rar_stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(rar_sequences, self.tokenizer)])
        self.rar_answer_stopping_criteria = transformers.StoppingCriteriaList(
            [StopOnSequence(rar_answer_sequences, self.tokenizer)])

        # SearchO1
        searcho1_sequences = ["<|end_search_query|>", " <|end_search_query|>", "<|end_search_query|>\n",
                              " <|end_search_query|>\n", "<|end_search_query|>\n\n", " <|end_search_query|>\n\n"]
        searcho1_res_sequences = ["<|end_search_result|>", " <|end_search_result|>", "<|end_search_result|>\n",
                                  " <|end_search_result|>\n", "<|end_search_result|>\n\n", " <|end_search_result|>\n\n"]
        self.searcho1_stopping_criteria = transformers.StoppingCriteriaList(
            [StopOnSequence(searcho1_sequences, self.tokenizer)])

        # SelfAsk
        selfask_sequences = ["Context:", "#", "Intermediate answer:", "Intermediate answer: ", "\nIntermediate answer:"]
        self.selfask_stopping_criteria = transformers.StoppingCriteriaList(
            [StopOnSequence(selfask_sequences, self.tokenizer)])

    def generate(
            self,
            messages,
            stopping_criteria=None,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7,
    ):
        if self.tokenizer.chat_template:
            input_prompt = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )

        input_ids = self.tokenizer.encode(input_prompt, return_tensors='pt').to(self.device)
        attention_mask = torch.ones_like(input_ids)
        outputs = self.generator.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            stopping_criteria=stopping_criteria,
            pad_token_id=self.tokenizer.eos_token_id,
            do_sample=do_sample,
            temperature=temperature
        )
        output_ = outputs[0]
        generated_tokens = output_[input_ids.shape[1]:]
        output_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return output_text, output_


class LLMGenerator_vllm:
    def __init__(self, model_name_or_path, args):
        import os
        from openai import OpenAI

        self.model_name = model_name_or_path
        base_url = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
        self.client = OpenAI(base_url=base_url, api_key="EMPTY")
        self.default_max_tokens = getattr(args, "max_new_tokens", 1024)

        # Qwen2.5 EOS token IDs (same as the HF implementation)
        self.curr_eos = [151645, 151643]

        # ReSearch, SearchR1, StepSearch
        self.rar_stopping_criteria = [
            "</search>", " </search>", "</search>\n",
            " </search>\n", "</search>\n\n", " </search>\n\n",
        ]

        self.rar_answer_stopping_criteria = [
            "</answer>", " </answer>", "</answer>\n",
            " </answer>\n", "</answer>\n\n", " </answer>\n\n",
        ]

        # SearchO1
        self.searcho1_stopping_criteria = [
            "<|end_search_query|>", " <|end_search_query|>",
            "<|end_search_query|>\n", " <|end_search_query|>\n",
            "<|end_search_query|>\n\n", " <|end_search_query|>\n\n",
        ]

        self.searcho1_res_sequences = [
            "<|end_search_result|>", " <|end_search_result|>",
            "<|end_search_result|>\n", " <|end_search_result|>\n",
            "<|end_search_result|>\n\n", " <|end_search_result|>\n\n",
        ]

        # SelfAsk
        self.selfask_stopping_criteria = [
            "Context:", "#", "Intermediate answer:",
            "Intermediate answer: ", "\nIntermediate answer:",
        ]

    def _get_stop_strings(self, stopping_criteria):
        if stopping_criteria is None:
            return None

        if stopping_criteria is self.searcho1_stopping_criteria:
            return ["<|end_search_query|>"]

        if stopping_criteria is self.rar_stopping_criteria:
            return ["</search>"]

        if stopping_criteria is self.rar_answer_stopping_criteria:
            return ["</answer>"]

        if stopping_criteria is self.selfask_stopping_criteria:
            return ["Context:", "Intermediate answer:", "#"]

        if stopping_criteria is self.searcho1_res_sequences:
            return ["<|end_search_result|>"]

        if isinstance(stopping_criteria, (list, tuple)):
            if any("<|end_search_query|>" in s for s in stopping_criteria):
                return ["<|end_search_query|>"]
            if any("<|end_search_result|>" in s for s in stopping_criteria):
                return ["<|end_search_result|>"]
            if any("</answer>" in s for s in stopping_criteria):
                return ["</answer>"]
            if any("</search>" in s for s in stopping_criteria):
                return ["</search>"]
            if any("Intermediate answer:" in s for s in stopping_criteria):
                return ["Context:", "Intermediate answer:", "#"]

        return None

    def generate(
            self,
            messages,
            stopping_criteria=None,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7,
    ):
        import torch

        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature if do_sample else 0.0,
            "max_tokens": max_new_tokens or self.default_max_tokens,
            "extra_body": {
                "include_stop_str_in_output": True,
                "return_token_ids": True,
            },
        }

        stop_strings = self._get_stop_strings(stopping_criteria)
        if stop_strings:
            kwargs["stop"] = stop_strings

        completion = self.client.chat.completions.create(**kwargs)

        choice = completion.choices[0]
        output_text = choice.message.content or ""

        # Read actual token IDs returned by the vLLM server.
        token_ids = getattr(choice, "token_ids", None)

        if not token_ids:
            raise RuntimeError(
                "The vLLM response did not contain token_ids. "
                "The server must support return_token_ids=True for this "
                "endpoint. No token IDs were fabricated from the text."
            )

        output_ = torch.tensor(token_ids, dtype=torch.long)

        return output_text, output_

