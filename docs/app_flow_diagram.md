# Full Application Flow Diagram

End-to-end flow from image input to final UI output (Mermaid code for figures/papers).

```mermaid
flowchart TD
    subgraph client [Client - React UI]
        A[User: Upload Image or Camera]
        A --> B[Select optional profile: diabetic, weight_goal]
        B --> C[POST /analyze-meal with image and form]
    end

    subgraph api [Backend - FastAPI]
        C --> D[Receive multipart request]
        D --> E[utils: read_image and validate]
        E --> F[Convert to RGB PIL Image]
    end

    subgraph preprocess [Image Preprocessing]
        F --> G[Resize to 224 x 224]
        G --> H[CenterCrop 224 x 224]
        H --> I[Normalize with ImageNet mean and std]
        I --> J[ToTensor and batch dim]
    end

    subgraph cnn [Convolutional Neural Network - ResNet-50]
        J --> K[Input to model on CPU or GPU]
        K --> L[Initial convolution layer: edge and texture detection]
        L --> M[Residual blocks: ResNet-50]
        M --> N[Deep feature extraction: high-level patterns]
        N --> O[Global Average Pooling]
        O --> P[Fully connected layer and classifier]
        P --> Q[Logits]
    end

    subgraph pred [Prediction]
        Q --> R[Softmax over classes]
        R --> S[Top-3 class indices and probabilities]
        S --> T[Map indices to class names via class_map.json]
        T --> U[Top-3 list: food name and confidence]
    end

    subgraph nutrition_block [Nutrition Engine]
        U --> V[Load nutrition_database.json per-food entries]
        V --> W[Weighted average: nutrition per food x confidence]
        W --> X[Estimated nutrition: calories, carbs, protein, fat, fiber per 100g]
    end

    subgraph health_block [Health Engine]
        X --> Y[Load health_rules.json and user profile]
        Y --> Z[Apply nutrient thresholds: high_carb, high_fat, etc.]
        Z --> AA[Build recommended_for, limit_for, avoid_for]
        AA --> AB[Generate portion_guidance and timing_advice]
        AB --> AC[Generate advice and suggestions lists]
    end

    subgraph response [API Response]
        AC --> AD[Build AnalyzeMealResponse]
        AD --> AE[nutrition: calories, carbs, protein, fat, fiber]
        AE --> AF[health_guidance: recommended_for, limit_for, advice, suggestions]
        AF --> AG[disclaimer: estimated based on visual analysis]
    end

    subgraph ui_result [UI - Result Display]
        AG --> AH[JSON response to frontend]
        AH --> AI[Display calories prominently]
        AI --> AJ[Display macros as progress bars]
        AJ --> AK[Display portion and timing guidance]
        AK --> AL[Display limit/avoid and advice]
        AL --> AM[Display disclaimer. No dish names or confidence shown]
    end

    client --> api
    response --> ui_result
```

## Simplified One-Page Version

Shorter version for slides or posters:

```mermaid
flowchart LR
    subgraph input [Input]
        I1[Food Image]
        I2[User Profile]
    end

    subgraph backend [Backend]
        P[Preprocess 224x224]
        M[ResNet-50 CNN]
        T[Top-3 Predictions]
        N[Weighted Nutrition]
        H[Health Rules]
    end

    subgraph output [Output]
        O1[Calories and Macros]
        O2[Portion and Timing]
        O3[Advice and Suggestions]
    end

    I1 --> P
    P --> M
    M --> T
    T --> N
    I2 --> H
    N --> H
    H --> O1
    H --> O2
    H --> O3
```

## Model-Only Flow (ResNet-50 CNN)

If you need a diagram focused only on the CNN and evaluation:

```mermaid
flowchart TD
    A[Input Food Image] --> B[Image Preprocessing]
    B --> B1[Resize 224 x 224]
    B1 --> B2[CenterCrop and Normalize]
    B2 --> B3[ToTensor]

    B3 --> C[ResNet-50 CNN]
    C --> C1[Initial convolution layer]
    C1 --> C2[Residual blocks: ResNet-50]
    C2 --> C3[Deep feature extraction]
    C3 --> C4[Global Avg Pooling]
    C4 --> C5[Fully connected layer]
    C5 --> C6[Softmax]

    C6 --> D[Class Probability Scores]
    D --> E[Top-3 Predictions with Confidence]

    E --> F[Evaluation Metrics]
    F --> F1[Accuracy]
    F --> F2[Precision]
    F --> F3[Recall]
    F --> F4[F1-Score]
    F --> F5[Confusion Matrix]

    F --> G[Output: Class Labels and Scores]
```

---

**Note:** The diagrams above use **ResNet-50 CNN** as the model. If your codebase currently uses EfficientNet-B3 in `backend/inference.py`, you can switch to ResNet-50 by changing `timm.create_model("efficientnet_b3", ...)` to `timm.create_model("resnet50", ...)` and ensuring your saved checkpoint (`best_model.pt`) was trained with ResNet-50; otherwise loading will fail due to architecture mismatch.
