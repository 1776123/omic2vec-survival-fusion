"""Enrich an explanation packet using a locally provisioned MedRAG PubMed index."""
import argparse
import json
from pathlib import Path
import sys


def enrich(packet, retriever, top):
    literature = packet['literature']
    evidence = {}
    for query_id, query in literature['queries'].items():
        snippets, scores = retriever.retrieve(query, k=top)
        evidence[query_id] = [
            dict(id=snippet['id'], title=snippet['title'], content=snippet['content'],
                 retrieval_score=float(score))
            for snippet, score in zip(snippets, scores, strict=True)
        ]
    literature.update(snippets=evidence, status='retrieved' if any(evidence.values()) else 'no_hits',
                      corpus='PubMed', retriever='BM25')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--medrag-src', type=Path, required=True, help='Local MedRAG src directory')
    parser.add_argument('--corpus-dir', type=Path, required=True, help='Local MedRAG corpus root')
    parser.add_argument('--top', type=int, default=3)
    args = parser.parse_args()
    if args.top < 1:
        parser.error('--top must be positive')
    root = Path(__file__).resolve().parents[1]
    for path in (args.medrag_src, args.corpus_dir):
        if not path.resolve().is_relative_to(root):
            parser.error('MedRAG assets must be inside this repository')
    if not (args.medrag_src/'utils.py').is_file():
        parser.error('MedRAG src/utils.py is missing')
    pubmed = args.corpus_dir/'pubmed'
    if not (pubmed/'chunk').is_dir() or not (pubmed/'index'/'bm25').is_dir():
        parser.error('A provisioned PubMed chunk directory and BM25 index are required')
    sys.path.insert(0, str(args.medrag_src.resolve()))
    from utils import RetrievalSystem

    packet = json.loads(args.packet.read_text(encoding='utf-8'))
    retriever = RetrievalSystem(retriever_name='BM25', corpus_name='PubMed',
                                db_dir=str(args.corpus_dir.resolve()))
    enrich(packet, retriever, args.top)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(packet, stream, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
