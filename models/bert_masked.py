
class BERTForMaskedLM(BERT):

    def __init__(self, loss_fn:nn.Module=nn.CrossEntropyLoss(), **kwargs):
        super().__init__(**kwargs)
        self.loss_fn = loss_fn

    def forward(self, x: Tensor, labels: Tensor):
        tokens = self.vocab_embed(x)
        pos = self.pos_encode(self.pos[:x.shape[1]])

        x = self.embed_drop(tokens + pos)

        for block in self.tfm_blocks:
            x = block(x)

        x = self.head_norm(x)

        # only select the masked tokens for predictions
        # reshapes x to (B*S, VS) and labels to (B*S)
        mask_tokens = labels != self.loss_fn.ignore_index
        x = x[mask_tokens]
        labels = labels[mask_tokens]

        logits = self.head(x)

        return {'logits': logits, 'loss': self.loss_fn(logits, labels)}
