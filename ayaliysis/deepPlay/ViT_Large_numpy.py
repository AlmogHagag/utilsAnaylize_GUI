import numpy as np

class VisionTransformer:
    def __init__(self, image_size=224, patch_size=16, num_classes=1000, dim=768, depth=12, heads=12):
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.dim = dim
        self.depth = depth
        self.heads = heads
        
        # Calculate number of patches
        self.num_patches = (image_size // patch_size) ** 2
        
        # Initialize weights for linear transformations
        self.Wq = np.random.randn(dim, dim)
        self.Wk = np.random.randn(dim, dim)
        self.Wv = np.random.randn(dim, dim)
        self.Wo = np.random.randn(dim, dim)
        self.Wc = np.random.randn(self.num_classes, dim)
        
        # MLP layers
        self.fc1 = np.random.randn(dim, 4 * dim)
        self.fc2 = np.random.randn(4 * dim, dim)
        
        # Positional embeddings
        self.positional_embedding = np.random.randn(self.num_patches + 1, dim)
        self.class_token = np.random.randn(1, dim)
        
        # Projection layer for patch embedding
        self.proj = np.random.randn(patch_size * patch_size * 3, dim)
    
    def preprocess_input(self, x):
        # Reshape input image into patches
        batch_size = x.shape[0]
        x = x.reshape(batch_size, self.num_patches, self.patch_size * self.patch_size * 3) # image size 224x224, 224/16= 14, num_patches=14*14, patch_size=16 pixels, channels = 3
        # embeding = patch_size^2*channels
        # (batchSize, num_patches, patch_size^2*channels==embeding) = (1,14x14,16x16x3) = (1,196,768)
        # Linear projection of flattened patches
        x = np.dot(x, self.proj)
        # self.proj.shape Witgh embeding patch_size^2*channelsxpatch_size^2*channels   (768,768)
        
        # Concatenate class token
        class_tokens = np.tile(self.class_token, (batch_size, 1, 1))   # class_tokens = (1,1,768), class_token.shape = (1,768)
        x = np.concatenate([class_tokens, x], axis=1)   # x.shape = (1,196+1,768) 
        
        # Add positional embedding  self.positional_embedding.shape = (196+1,768)
        x += self.positional_embedding   
        return x
    
    def softmax(self, x):
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)
    
    def multi_head_attention(self, x):
        batch_size, num_tokens, _ = x.shape
        
        # Linear transformations for queries, keys, values
        queries = np.dot(x, self.Wq).reshape(batch_size, num_tokens, self.heads, self.dim // self.heads)
        keys = np.dot(x, self.Wk).reshape(batch_size, num_tokens, self.heads, self.dim // self.heads)
        values = np.dot(x, self.Wv).reshape(batch_size, num_tokens, self.heads, self.dim // self.heads)
        
        # Transpose to shape (batch_size, heads, num_tokens, dim // heads)
        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)
        
        # Compute attention scores
        attention_scores = np.matmul(queries, keys.transpose(0, 1, 3, 2))  # shape: (batch_size, heads, num_tokens, num_tokens)
        attention_scores /= np.sqrt(self.dim // self.heads)
        attention_probs = self.softmax(attention_scores)
        
        # Weighted sum
        weighted_sum = np.matmul(attention_probs, values)  # shape: (batch_size, heads, num_tokens, dim // heads)
        
        # Reshape and concatenate heads
        weighted_sum = weighted_sum.transpose(0, 2, 1, 3).reshape(batch_size, num_tokens, self.dim)  # shape: (batch_size, num_tokens, dim)
        
        return np.dot(weighted_sum, self.Wo)
    
    def forward(self, x):
        x = self.preprocess_input(x)   # (1,196+2,768)
        
        # Multi-head attention and MLP layers
        for _ in range(self.depth):
            attn_output = self.multi_head_attention(x)  # attn_output = (1,196+1,768)
            x = x + attn_output  # Add & Norm        x.shape = (1,196+1,768)
            
            # MLP
            mlp_output = np.dot(x, self.fc1)     # self.fc1.shape = (768, 3072)
            mlp_output = np.maximum(0, mlp_output)  # ReLU activation  (1, 197, 3072)
            mlp_output = np.dot(mlp_output, self.fc2)   # self.fc2.shape = (3072, 768) mlp_output.shape(1,196,768)
            x = x + mlp_output  # Add & Norm        (1,196,768)
        
        # Class token
        class_token = x[:, 0]  # shape: (batch_size, dim), dim is the embeding size (1,768)
        
        # Output logits
        logits = np.dot(class_token, self.Wc.transpose())    # self.Wc == (768, 1000)
        # logits.shape  = (1,1000)
        return logits

# Example usage
print('Vit arch, only for classification, this is why we only use ZO == class_token = x[:, 0] LINE 96')
model = VisionTransformer(dim=768)  # Set dim to 768 for compatibility
x = np.random.randn(1, 3, 224, 224)  # Example input tensor
logits = model.forward(x)
print(logits.shape)  # Output shape of logits
