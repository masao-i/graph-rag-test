from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# LangChain関連ライブラリ
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv


# 以下処理
load_dotenv()
graphdb = Neo4jGraph()

model = OllamaLLM(model="gemma4:e2b", temperature=0.1,num_ctx=16384)

def create_index():
    print("ドキュメントを読み込んでDBに登録します。")


    # ローカルディレクトリに配置したファイルの一覧取得
    docs_dir = Path(__file__).resolve().parent / "local_documents"
    ldr = DirectoryLoader(
        str(docs_dir),  # 登録するドキュメントを配置するローカルディレクトリパス
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True},
        )


    #ドキュメントの読み込みを実施
    raw_docs = ldr.load()


    # 読み込んだドキュメントをチャンクに分割
    txt_sp = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=24)
    docs = txt_sp.split_documents(raw_docs)


    # 文字情報からグラフ情報へのコンバート
    llm_graph_transformer = LLMGraphTransformer(llm=model)
    graph_docs = llm_graph_transformer.convert_to_graph_documents(docs)


    # GraphDBに登録(indexing)
    graphdb.add_graph_documents(graph_docs, baseEntityLabel=True ,include_source=True)
    print("インデキシングが完了しました。")

def del_index():
    print("データベースをクリアします。")
    graphdb.query("MATCH (n) DETACH DELETE n")
    print("データベースのクリアが完了しました。")


def query_llm ( user_pmt: str):
    print(f"質問を受け付けました: {user_pmt}")
    records = graphdb.query("match (x)-[r]->(y) return x, r, y")

    documents = []
    for rec in records:

        x = rec["x"]  # ノードxのプロパティ辞書
        r = rec["r"]  # リレーションシップのタプル (source_dict, "REL_TYPE", target_dict)
        y = rec["y"]  # ノードyのプロパティ辞書

        # ノードの表示名を取得
        x_name = x.get("id") 
        y_name = y.get("id") 

        rel_type = r[1] if isinstance(r, tuple) else str(r)

        # 自然言語の1文（トリプル）としてテキスト化
        text = f"{x_name} -[{rel_type}]-> {y_name}"
        documents.append(text)
    
    pmt_all = ChatPromptTemplate.from_template('''\
    以下のグラフ構造のみを踏まえて質問に回答してください。


    グラフ構造: """
    {context}
    """


    質問: """
    {user_pmt}
    """
    ''')


    chain = (
        { "context": lambda _: documents , "user_pmt": RunnablePassthrough() }
        | pmt_all
        | model
        | StrOutputParser()
    )


    ai_msg = chain.invoke(user_pmt)
    print(f"LLMの応答: {ai_msg}")

def main():
    parser = argparse.ArgumentParser(description="LangChainベースのRAGシステム")
    parser.add_argument("-a", "--add", action="store_true", help="ドキュメント登録・インデックス作成")
    parser.add_argument("-d", "--delete", action="store_true", help="データベースクリア")
    parser.add_argument("-q", "--query", type=str, help="LLMへ質問文を行う")
    args = parser.parse_args()


    if args.add:
        create_index()
    elif args.delete:
        del_index()
    elif args.query:
        query_llm(args.query)
    else:
        print("いずれかのオプションを指定してください。-h オプションで使用方法を確認できます。")


if __name__ == "__main__":
    main()