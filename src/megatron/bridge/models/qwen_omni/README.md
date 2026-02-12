# Qwen3 Omni

## Model

* Audio: AuT encoder
* Text: Qwen tokenizer
* Image and Video: vision encoder from Qwen3-VL, init from SigLIP2-So400m.
* TM-RoPE:

## Reference

### Qwen3 VL in MBridge

* Use mcore `Qwen3VLVisionModel`.


```python
class Qwen3VLModel(MegatronModule):
    def __init__(
        self,
        language_transformer_config: Qwen3VLTransformerConfig,
        language_transformer_layer_spec: ModuleSpec,
        vision_transformer_config: Qwen3VLConfigHF,
        # ...
    ) -> None:

        self.vision_model = Qwen3VLVisionModel()
        self.language_model = Qwen3VLGPTModel()

    def shared_embedding_or_output_weight(self):
        pass

    def set_input_tensor(self, input_tensor) -> None:
        if self.pre_process:
            self.encoder_hidden_state = input_tensor[0]
        else:
            self.language_model.set_input_tensor(input_tensor[0])

    def freeze(self):
        pass

    def forward(
        self,
        input_ids: torch.Tensor,
        # ...
    ) -> torch.Tensor:

        # JQ: This part is quite complex
        # Prepare combined_embeddings if preprocess
        # Prepare visual_pos_masks and deepstack_visual_embeds
        # Prepare position_ids

        output = self.language_model()
```

## Qwen3 Omni from ROLL

* Use audio and vision model from HF
* audio model is used only in `construct_inputs_embeds`
* Input can contain either images or videos, not both at the same time.
* Taler and code2wav is constructed, but NOT used.

```python
class Qwen3OmniMoeModel(Qwen3VLModel):

    def __init__(self, config: "Qwen3OmniMoeConfig", **kwargs):
        Qwen3VLGPTModel.__init__(self, config, **kwargs)

        if self.pre_process:
            self.audio_model = Qwen3OmniMoeAudioEncoder._from_config()
            self.vision_model = Qwen3OmniMoeVisionEncoder._from_config()

        if self.post_process:
                self.talker = Qwen3OmniMoeTalkerForConditionalGeneration._from_config()
                self.code2wav = Qwen3OmniMoeCode2Wav._from_config()

    def construct_inputs_embeds(self):
        return inputs_embeds, visual_pos_masks, deepstack_visual_embeds

    def forward(self):

        position_ids, _ = self.get_rope_index()

        inputs_embeds = self.embedding(input_ids=cp_batch["input_ids"], position_ids=None)
        inputs_embeds, visual_pos_masks, deepstack_visual_embeds = self.construct_inputs_embeds()

        return super(Qwen3VLModel, self).forward(
            decoder_input=inputs_embeds,
            labels=labels,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds
        )
```
