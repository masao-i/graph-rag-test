# graph-rag-test


[ローカル環境で動かす、グラフRAGの基礎 ～LLM活用入門7回～](https://www.ntt-tx.co.jp/column/250825/) のコードをベースにテキストからナレッジグラフを作成し、質問に回答する。

環境設定は記事を参考のこと
DB: Neo4j
LLM: gemma4:e2b

例：

\> python langchain_ollama_graphrag.py -q "NTTテクノクロスの前の会社名はなにか 。"


質問を受け付けました: NTTテクノクロスの前の会社名はなにか。
LLMの応答: 提供されたトリプルに基づくと、NTTテクノクロス株式会社は「NTTソフトウェア and NTTアイティ」の合併によって形成されました。
