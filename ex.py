from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

sen1 = "The bank of the river is beautiful"
sen2 = "I went to the bank to deposit money"

input1 = tokenizer(sen1, return_tensors='pt')
output1 = model(**input1) # ** thay cho việc truyền tất cả cả tham số  
emb1 = output1.last_hidden_state

input2 = tokenizer(sen2, return_tensors='pt')
output2 = model(**input2) 
emb2 = output2.last_hidden_state


print(emb1.shape)
print(emb2.shape)