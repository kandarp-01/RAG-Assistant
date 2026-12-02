from langchain_community.document_loaders import WebBaseLoader

url="https://openai.com/index/gpt-6-astra-next-generation-work/"
data=WebBaseLoader(url)

docs=data.load()

print(docs[0].page_content)