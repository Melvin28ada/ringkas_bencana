import mlflow
import pandas as pd
from transformers import BertTokenizer, EncoderDecoderModel

from model.inference import ringkas


class RingkasBencanaModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        checkpoint = context.artifacts["checkpoint"]
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = EncoderDecoderModel.from_pretrained(checkpoint, local_files_only=True)
        self.model.eval()

    def predict(self, context, model_input, params=None):
        ringkasan = [ringkas(teks, self.tokenizer, self.model) for teks in model_input["text"]]
        return pd.DataFrame({"ringkasan": ringkasan})


mlflow.models.set_model(RingkasBencanaModel())
