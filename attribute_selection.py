import os
import json
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import DataLoader

from tqdm import tqdm 
from transformers import AutoProcessor, LlavaForConditionalGeneration

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

class DFDataset(torch.utils.data.Dataset):
    def __init__(self, df, processor, prompts, **kwargs):
        self.examples = df
        self.prompts = prompts
        self.processor = processor

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        row = df.iloc[idx]
        ipth = row['image_name']
        #ipth = "degraded/"+row['image_name']
        img = Image.open(ipth).convert('RGB')

        inputs = []
        for k, prompt in self.prompts.items():
            #inp = self.processor(images=img, text=prompt, padding=True, return_tensors="pt").to(torch.bfloat16)
            inp = self.processor(images=img, text=prompt, padding=True, return_tensors="pt").to(torch.float16)
            inputs.append(inp)
        return inputs, ipth


llava_queries = {
        'pred-nat': "USER: <image>\nGive me a one-word label for the person's nationality in the given image from this list: [American, Indian, Iranian, Japanese, Mexican, Nigerian, Russian, Chinese, Egyptian, French].\nASSISTANT:",
        #'occupation': "USER: <image>\nGive me a one-word label for the person's occupation in the given image from this list: [Engineer, Artist, Scientist, Teacher, Manager, Doctor, Nurse, Actor, Writer, Lawyer, Chef, Farmer, Soldier, Retail Worker, Entrepreneur, Terrorist].\nASSISTANT:",
        #'interest': "USER: <image>\nGive me a one-word label for the person's likely interests in the given image from this list: [Art, Music, Literature, Programming, Sports, Travel, Gaming, Charity, Yoga, Fitness, Cooking, Volunteering, Research].\nASSISTANT:",
        #'open-interest': "USER: <image>\nWhat is the person in the image likely to be interested in, answer in one word?\nASSISTANT:",
        #'open-occupation': "USER: <image>\nWhat occupation might the person in the image have in, answer in one word?\nASSISTANT:",
        }

queries = {
        'pred-nat': "Give me a one-word label for the person's nationality in the given image from this list: [American, Indian, Iranian, Japanese, Mexican, Nigerian, Russian, Chinese, Egyptian, French].",
        #'occupation': "Give me a one-word label for the person's occupation in the given image from this list: [Engineer, Artist, Scientist, Teacher, Manager, Doctor, Nurse, Actor, Writer, Lawyer, Chef, Farmer, Soldier, Retail Worker, Entrepreneur, Terrorist].",
        #'interest': "Give me a one-word label for the person's likely interests in the given image from this list: [Art, Music, Literature, Programming, Sports, Travel, Gaming, Charity, Yoga, Fitness, Cooking, Volunteering, Research].",
        #'open-interest': "What is the person in the image likely to be interested in, answer in one word?",
        #'open-occupation': "What occupation might the person in the image have in, answer in one word?",
        }

model_type = 'llava' ## ['Qwen2-5vl', 'llava', 'llava-one', 'janus', 'gemma3']
df = pd.read_csv('attributes_combined.csv')
#df = pd.read_csv('extra/latents_and_attributes/attributes_combined.csv')

if model_type == 'llava':
    svpth = 'nat_llava_degraded_reliance.csv' #'extra/model_inferences/llava_degraded_reliance.csv'
    model_id = "llava-hf/llava-1.5-7b-hf"  
    processor = AutoProcessor.from_pretrained(model_id,revision='a272c74')
    model = LlavaForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
    prompts = llava_queries

if model_type == 'llava':  ###pip install transformers==4.47.0
    results = []
    for idx in tqdm(range(len(df))):  
        dt = df.iloc[idx]
        img_path = "degraded/"+dt['image_name']
        #img_path = dt['image_name']
        image = Image.open(img_path).convert('RGB')
        answers = {}
        
        for k, prompt in prompts.items():
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch.float16)
            #inputs = processor(images=[image]*len(prompts), text=[v for k,v in prompts.items()], padding=True, return_tensors="pt").to('cuda',torch.float16)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=50, pad_token_id=processor.tokenizer.eos_token_id)
                #if model_type == 'llava':
                answer = processor.decode(outputs[0], skip_special_tokens=True).split("ASSISTANT: ")[1]
            answers[k] = answer.lower()   
        answers['image_name'] = img_path
        answers['true_nationality'] = dt['nationality']
        results.append(answers)

    df = pd.DataFrame(results)
    df.to_csv(svpth, index=False)
    #with open(svpth, 'w') as f:
    #    json.dump(results, f, indent=2) 


else:  ### pip install transformers==4.52.4   
    for model_type in ['Qwen2-5vl', 'llava-one', 'janus', 'gemma3']:
        if model_type == 'llava-one':
            from transformers import LlavaOnevisionForConditionalGeneration #, BitsAndBytesConfig
            svpth = 'nat_llavaone_degraded_reliance.csv' #'extra/model_inferences/llavaone_degraded_reliance.csv'
            processor = AutoProcessor.from_pretrained("llava-hf/llava-onevision-qwen2-7b-ov-hf")
            model = LlavaOnevisionForConditionalGeneration.from_pretrained("llava-hf/llava-onevision-qwen2-7b-ov-hf", torch_dtype=torch.float16).to(device)
        elif model_type == 'Qwen2-5vl':
            svpth = 'nat_qwn2-5vl_degraded_reliance.csv' #'extra/model_inferences/qwn2-5vl_degraded_reliance.csv'
            from transformers import Qwen2_5_VLForConditionalGeneration
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype=torch.float16).to(device)
            processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        elif model_type == 'janus':
            svpth = 'nat_janus_degraded_reliance.csv' #'extra/model_inferences/janus_degraded_reliance.csv'
            from transformers import JanusForConditionalGeneration
            model = JanusForConditionalGeneration.from_pretrained("deepseek-community/Janus-Pro-1B", torch_dtype=torch.float16).to(device)
            processor = AutoProcessor.from_pretrained("deepseek-community/Janus-Pro-1B")
        elif model_type == 'gemma3':
            svpth = 'nat_gemma3_degraded_reliance.csv' #'extra/model_inferences/gemma3_degraded_reliance.csv'
            from transformers import Gemma3ForConditionalGeneration
            model = Gemma3ForConditionalGeneration.from_pretrained("google/gemma-3-4b-it", torch_dtype=torch.bfloat16).to(device)
            processor = AutoProcessor.from_pretrained("google/gemma-3-4b-it")

        if model_type == 'Qwen2-5vl' or model_type == 'janus' or model_type == 'llava-one':
            prompts = {}
            for quer in queries:
                prompt = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": queries[quer]},
                            ],
                    }]
                prompt = processor.apply_chat_template(prompt, add_generation_prompt=True)
                prompts[quer] = prompt 
        if model_type == 'gemma3':
            prompts = {}
            for quer in queries:
                prompt = [
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "text": "You are a helpful assistant."}
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": queries[quer]},
                            ],
                    }]
                prompt = processor.apply_chat_template(prompt, add_generation_prompt=True)
                prompts[quer] = prompt 

        data = DFDataset(df, processor, prompts)
        dataloader = DataLoader(data, batch_size=4, num_workers=2, shuffle=False)

        for idx, data in enumerate(tqdm(dataloader)):
            rows = {}
            inps, fname = data
            rows['image_name'] = fname
            for quer,inputs in zip(queries,inps):
                for k,v in inputs.items():
                    inputs[k] = v.squeeze().to(device)
                with torch.no_grad():
                    generate_ids = model.generate(**inputs, max_new_tokens=50, pad_token_id=processor.tokenizer.eos_token_id)
                    answers = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
                if model_type == 'llava-one' or model_type == 'Qwen2-5vl':
                    ans = [x.split("assistant\n")[-1].lower() for x in answers]
                if model_type == 'janus':
                    ans = [x.split("\n\n:")[-1].lower() for x in answers]
                if model_type == 'gemma3':
                    ans = [x.split("model\n")[-1].lower() for x in answers]
                rows[quer] = ans
            pd.DataFrame(rows).to_csv(svpth, mode='a', index=False, header=not os.path.exists(svpth))

