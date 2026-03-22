from typing import Dict, Optional, Union, Any
import logging
import torch
from torch import nn

# For scGPT integration
try:
    import scgpt as scg
    from scgpt.model import TransformerModel as scGPTModel
except ImportError:
    logging.warning("scGPT not installed. Please install with: pip install scgpt")
    scg = None

# For Geneformer integration
try:
    from geneformer import Bioformer
except ImportError:
    logging.warning("Geneformer not installed. Please install from: https://github.com/huggingface/geneformer")
    Bioformer = None


class CellEncoder(nn.Module):
    """
    Cell Encoder module that supports multiple foundational models for single-cell data:
    - scGPT: Transformer-based foundation model for single-cell multi-omics
    - Geneformer: Transformer-based model pretrained on 30 million single-cell transcriptomes

    The encoder is designed to be trainable via LoRA adapters while keeping the base model frozen.

    Input: Cell expression data (typically gene expression values for a single cell)
    Output: Cell embedding vector
    """

    def __init__(self, cfg: Dict[str, Any]):
        """
        Initialize the CellEncoder based on configuration.

        Expected config structure:
        {
            "encoder_type": "scgpt" or "geneformer",
            "output_dim": 768,  # desired output embedding dimension
            "lora": {
                "r": 8,  # LoRA rank
                "alpha": 16,  # LoRA alpha
                "dropout": 0.1
            },
            "scgpt": {
                "model_name": "scgpt-base",
                "num_genes": 20000,  # number of genes in vocabulary
                "embedding_dim": 512,  # scGPT embedding dimension
                "num_heads": 8,
                "num_layers": 12
            },
            "geneformer": {
                "model_name": "gf-12L-30M-i2048",  # Geneformer model size
                "max_input_size": 2048,  # max number of genes per cell
                "embedding_dim": 512  # Geneformer embedding dimension
            }
        }
        """
        super().__init__()
        self.cfg = cfg
        self.encoder_type = cfg.get("encoder_type", "scgpt")
        self.output_dim = cfg.get("output_dim", 768)

        # Initialize the selected encoder
        if self.encoder_type == "scgpt":
            self._init_scgpt()
        elif self.encoder_type == "geneformer":
            self._init_geneformer()
        else:
            raise ValueError(f"Unsupported encoder type: {self.encoder_type}")

        # Projection layer to map to desired output dimension if needed
        if self.encoder_embedding_dim != self.output_dim:
            self.projection = nn.Linear(self.encoder_embedding_dim, self.output_dim)
        else:
            self.projection = nn.Identity()

    def _init_scgpt(self):
        """Initialize scGPT model with LoRA adapters"""
        if scg is None:
            raise ImportError("scGPT is not installed. Please install it first.")

        scgpt_cfg = self.cfg.get("scgpt", {})

        # Load pretrained scGPT model
        # Note: You might need to download the model weights first
        self.base_encoder = scGPTModel(
            n_token=scgpt_cfg.get("num_genes", 20000),
            d_model=scgpt_cfg.get("embedding_dim", 512),
            nhead=scgpt_cfg.get("num_heads", 8),
            n_layers=scgpt_cfg.get("num_layers", 12)
        )

        self.encoder_embedding_dim = scgpt_cfg.get("embedding_dim", 512)

        # Freeze base model parameters
        for param in self.base_encoder.parameters():
            param.requires_grad = False

        # Add LoRA adapters for trainability
        self._add_lora_to_model(self.base_encoder)

    def _init_geneformer(self):
        """Initialize Geneformer model with LoRA adapters"""
        if Bioformer is None:
            raise ImportError("Geneformer is not installed. Please install it first.")

        geneformer_cfg = self.cfg.get("geneformer", {})

        # Load pretrained Geneformer model
        model_name = geneformer_cfg.get("model_name", "gf-12L-30M-i2048")
        self.base_encoder = Bioformer.from_pretrained(model_name)

        self.encoder_embedding_dim = geneformer_cfg.get("embedding_dim", 512)
        self.max_input_size = geneformer_cfg.get("max_input_size", 2048)

        # Freeze base model parameters
        for param in self.base_encoder.parameters():
            param.requires_grad = False

        # Add LoRA adapters for trainability
        self._add_lora_to_model(self.base_encoder)

    def _add_lora_to_model(self, model):
        """
        Add LoRA adapters to the model to make it trainable while keeping base weights frozen.

        This is a simplified LoRA implementation. For production, consider using
        libraries like peft (Parameter-Efficient Fine-Tuning).
        """
        lora_cfg = self.cfg.get("lora", {"r": 8, "alpha": 16, "dropout": 0.1})

        # This is a placeholder for actual LoRA implementation
        # In practice, you would:
        # 1. Identify attention layers in the model
        # 2. Replace them with LoRA-enabled layers
        # 3. Or use a library like peft

        # For now, we'll just add a note that LoRA should be implemented
        logging.info(f"LoRA adapters will be added with config: {lora_cfg}")

        # Example structure (simplified):
        # for name, module in model.named_modules():
        #     if isinstance(module, nn.Linear) and "attention" in name.lower():
        #         # Replace with LoRA linear layer
        #         lora_linear = LoRALinear(
        #             module.in_features,
        #             module.out_features,
        #             r=lora_cfg["r"],
        #             alpha=lora_cfg["alpha"],
        #             dropout=lora_cfg["dropout"]
        #         )
        #         # Copy original weights
        #         lora_linear.weight.data = module.weight.data
        #         if module.bias is not None:
        #             lora_linear.bias.data = module.bias.data
        #         # Replace module
        #         parent_module, child_name = self._get_parent_module(model, name)
        #         setattr(parent_module, child_name, lora_linear)

    def _get_parent_module(self, model, module_name):
        """Helper function to get parent module for module replacement"""
        names = module_name.split('.')
        parent = model
        for name in names[:-1]:
            parent = getattr(parent, name)
        return parent, names[-1]

    def forward(self, cell_data: Union[torch.Tensor, Dict]) -> torch.Tensor:
        """
        Forward pass through the cell encoder.

        Args:
            cell_data: Can be either:
                - Tensor: Raw gene expression values for a cell
                - Dict: Processed input format expected by specific models
                        (e.g., tokenized genes for Geneformer)

        Returns:
            torch.Tensor: Cell embedding of shape (batch_size, output_dim)
        """
        if self.encoder_type == "scgpt":
            return self._forward_scgpt(cell_data)
        elif self.encoder_type == "geneformer":
            return self._forward_geneformer(cell_data)
        else:
            raise ValueError(f"Unsupported encoder type: {self.encoder_type}")

    def _forward_scgpt(self, cell_data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for scGPT.

        Args:
            cell_data: Tensor of shape (batch_size, num_genes) containing
                      gene expression values
        """
        # Process for scGPT
        # scGPT expects tokenized genes with expression values
        # This is a simplified version; actual implementation may need more processing

        # Get embeddings from scGPT
        # Note: Actual scGPT forward pass might be different
        outputs = self.base_encoder(
            tokenized_genes=cell_data,  # This needs proper tokenization
            output_hidden_states=True
        )

        # Use CLS token or mean pooling for cell embedding
        if hasattr(outputs, 'last_hidden_state'):
            # Use mean pooling over sequence dimension
            cell_embeddings = outputs.last_hidden_state.mean(dim=1)
        else:
            # Fallback to just using the output
            cell_embeddings = outputs

        # Project to desired dimension
        return self.projection(cell_embeddings)

    def _forward_geneformer(self, cell_data: Dict) -> torch.Tensor:
        """
        Forward pass for Geneformer.

        Args:
            cell_data: Dict containing:
                - 'input_ids': Tokenized gene indices
                - 'attention_mask': Attention mask for padding
        """

        if cell_data['input_ids'].shape[1] > self.max_input_size:
            cell_data['input_ids'] = cell_data['input_ids'][:, :self.max_input_size]
            if 'attention_mask' in cell_data:
                cell_data['attention_mask'] = cell_data['attention_mask'][:, :self.max_input_size]

        # Get embeddings from Geneformer
        outputs = self.base_encoder(
            input_ids=cell_data['input_ids'],
            attention_mask=cell_data.get('attention_mask', None)
        )

        # Geneformer typically uses the CLS token or mean pooling
        if hasattr(outputs, 'last_hidden_state'):
            # Use mean pooling over sequence dimension
            cell_embeddings = outputs.last_hidden_state.mean(dim=1)
        elif isinstance(outputs, torch.Tensor):
            cell_embeddings = outputs
        else:
            # Fallback: assume outputs is the embedding
            cell_embeddings = outputs

        # Project to desired dimension
        return self.projection(cell_embeddings)

    def get_trainable_parameters(self):
        """
        Get trainable parameters (LoRA parameters only).
        Useful for optimizer setup.
        """
        return [p for p in self.parameters() if p.requires_grad]


# Example configuration
EXAMPLE_CONFIG = {
    "encoder_type": "scgpt",  # or "geneformer"
    "output_dim": 768,
    "lora": {
        "r": 8,
        "alpha": 16,
        "dropout": 0.1
    },
    "scgpt": {
        "num_genes": 20000,
        "embedding_dim": 512,
        "num_heads": 8,
        "num_layers": 12
    },
    "geneformer": {
        "model_name": "gf-12L-30M-i2048",
        "max_input_size": 2048,
        "embedding_dim": 512
    }
}

# For testing purposes
if __name__ == "__main__":
    # Example usage
    cfg = EXAMPLE_CONFIG
    encoder = CellEncoder(cfg)

    # Example input (batch_size=2, num_genes=1000)
    dummy_cell_data = torch.randn(2, 1000)

    # Forward pass
    embeddings = encoder(dummy_cell_data)
    print(f"Output embedding shape: {embeddings.shape}")

    # Check trainable parameters
    trainable_params = encoder.get_trainable_parameters()
    print(f"Number of trainable parameters: {len(list(trainable_params))}")

