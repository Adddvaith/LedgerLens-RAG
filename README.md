# LedgerLens RAG

Search procurement policies and answer questions with verifiable source excerpts.

A purchasing analyst can inspect the passages behind a proposed answer. Word and character TF-IDF scores blend exact terms with partial matches. Low similarity triggers abstention before generation. The optional model selects a supporting quote and drafts an answer. A substring check rejects fabricated quotes, but cannot verify the interpretation.

Replace the policy map with short, uniquely keyed passages. Tune the 0.14 cutoff on representative queries before relying on it. The included policies are fictional.

## Run locally

Use Python 3.12 in a virtual environment. The default run uses the included synthetic fixture.

```sh
python -m pip install -r requirements.txt
python main.py
python -m unittest -v
```

Copy [sample.json](sample.json) to `private-input.json`, edit the values and run `python main.py private-input.json`. Keep sensitive records out of version control.

## Local inference

With Ollama running and a model installed, run `python main.py sample.json --model llama3.1:8b`. This sends input to the local Ollama endpoint. Review generated content before use. The default run and CI need no model.

## Example result

~~~json
{
  "status": "retrieved",
  "evidence": [
    {
      "source": "PO-07",
      "text": "The finance director approves purchases above AED 5000.",
      "score": 0.7557
    },
    {
      "source": "PO-02",
      "text": "Purchases below AED 500 require team lead approval.",
      "score": 0.2378
    }
  ]
}
~~~

See [one local Llama 3.1 8B run](model-example.json) on the same synthetic input. Generated keys and values can vary. This small example demonstrates behavior and cannot establish general accuracy.
