"""Hello world 1: dspy.Predict, one model call.

Run it:  uv run python s3_hello/predict.py

What to look for in the trace (program "hello-predict" on Cmpnd):
  1. The Predict span: the module, its signature and its instructions.
  2. The adapter's format step: DSPy turns the signature and inputs into chat messages.
  3. The LM call: the exact messages sent to the model, the reply, tokens and cost.
  4. The adapter's parse step: DSPy reads the reply back into the `answer` field.
That is all a "prompt" is in DSPy: a signature, formatted by an adapter.
"""

import dspy

from workshop.tracing import flush, program, run


class Answer(dspy.Signature):
    """Answer the question in one or two short sentences."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


qa = program("hello-predict", dspy.Predict(Answer))

if __name__ == "__main__":
    pred = run(qa, question="What is context engineering, in one sentence?")
    print(pred.answer)
    flush()
