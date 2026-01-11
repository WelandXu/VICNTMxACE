import re
from tqdm import tqdm
import math

def create_messages_word_intrusion(topics):
    all_messages = []

    for topic in topics:
        sys_role = 'You are a helpful assistant evaluating the top words of a topic model output for a given topic. Select which word is the least related to all other words. If multiple words do not fit, choose the word that is most out of place.'
        instruction = '''Reply with a single word. Do not provide me explanations.'''

        messages = []
        messages.append({"role": "system", "content": sys_role + ' ' + instruction})
        messages.append({"role": "user", "content": topic})
        all_messages.append(messages)

    return all_messages

def create_messages_topic_rating(topics):
    all_messages = []
    
    for topic in topics:
        sys_role = 'You are a helpful assistant evaluating the top words of a topic model output for a given topic. Please rate how related the following words are to each other on a scale from 1 to 3 ("1" = not very related, "2" = moderately related, "3" = very related).'
        instruction = '''Reply with a single number, indicating the overall appropriateness of the topic. Do not provide me explanations.'''
        messages = []
        messages.append({"role": "system", "content": sys_role + ' ' + instruction})
        messages.append({"role": "user", "content": topic})
        all_messages.append(messages)
    
    return all_messages

def batch_generator(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]
def extract_text_between_strings(text, string1, string2):
    pattern = re.escape(string1) + r'(.*?)' + re.escape(string2)
    matches = re.findall(pattern, text, re.DOTALL)
    return matches

def generate_intruders_from_LLM(model, tokenizer, topics, save_path, batch_size=1, max_new_tokens=10):
    messages = create_messages_word_intrusion(topics)
    message_batches = batch_generator(messages, batch_size)
    n_batches = math.ceil(len(messages) / batch_size)
    answers=[]
    print('Running LLM Inference for word intrusion...')
    for messages in tqdm(message_batches, total=n_batches):
        encodeds = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", truncation=False, padding=True).cuda()
        generated_outputs = model.generate(encodeds,
                                 pad_token_id=tokenizer.pad_token_id,
                                 max_new_tokens=max_new_tokens,
                                 do_sample=False,
                                 num_return_sequences=1,
                                 temperature=None,
                                 top_p=None,
                                 output_scores=True,
                                 return_dict_in_generate=True)

        batch_generated_ids = generated_outputs.sequences.cpu().numpy()
        n_opt = batch_generated_ids.shape[0]
        input_length = encodeds.shape[1]

        for i in range(n_opt):
            # generated text
            generated_sequence = batch_generated_ids[i]
            new_tokens = generated_sequence[input_length:]  # Exclude the input tokens
            decoded_sequence = tokenizer.decode(new_tokens, skip_special_tokens=True)

            # parse answer
            answer = decoded_sequence.replace('"', "'")
            print(answer)
            answers.append(answer)
    # save answer to file
    with open(save_path, 'w') as file:
        file.write('\n'.join(answers))
    return answers

def generate_ratings_from_LLM(model, tokenizer, topics, save_path, batch_size=1, max_new_tokens=10):
    messages = create_messages_topic_rating(topics)
    message_batches = batch_generator(messages, batch_size)
    n_batches = math.ceil(len(messages) / batch_size)
    answers=[]
    answers_num=[]
    print('Running LLM Inference for rating topics ...')
    for messages in tqdm(message_batches, total=n_batches):
        print(messages)
        encodeds = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", truncation=False, padding=True).cuda()
        generated_outputs = model.generate(encodeds,
                                 pad_token_id=tokenizer.pad_token_id,
                                 max_new_tokens=max_new_tokens,
                                 do_sample=False,
                                 num_return_sequences=1,
                                 temperature=None,
                                 top_p=None,
                                 output_scores=True,
                                 return_dict_in_generate=True)

        batch_generated_ids = generated_outputs.sequences.cpu().numpy()
        n_opt = batch_generated_ids.shape[0]
        input_length = encodeds.shape[1]

        for i in range(n_opt):
            # generated text
            generated_sequence = batch_generated_ids[i]
            new_tokens = generated_sequence[input_length:]  # Exclude the input tokens
            decoded_sequence = tokenizer.decode(new_tokens, skip_special_tokens=True)

            # parse answer
            answer = decoded_sequence.replace('"', "'")
            print(answer)
            answers.append(answer)
            answers_num.append(float(answer))
    # save answer to file
    with open(save_path, 'w') as file:
        file.write('\n'.join(answers))
    return answers_num