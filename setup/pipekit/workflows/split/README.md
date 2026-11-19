```txt
[1. split_prepare] ─► Pin dynamic dims (batch=1, keypoints=K) & constant-fold via onnxsim[span_33](start_span)[span_33](end_span)[span_34](start_span)[span_34](end_span)
        │
        ▼
[2. split_search]  ─► Reverse-walk from ALL head ops + query DFC parser until clean cut[span_35](start_span)[span_35](end_span)[span_36](start_span)[span_36](end_span)
        │
        ▼
[3. split_extract] ─► Slice graph into backbone.onnx + tail.onnx; assert len(tail) < len(backbone)[span_37](start_span)[span_37](end_span)[span_38](start_span)[span_38](end_span)
        │
        ▼
[4. split_verify]  ─► Run ONNX Runtime FP32 equivalence check (full vs. backbone -> tail)[span_39](start_span)[span_39](end_span)[span_40](start_span)[span_40](end_span)
        │
        ▼
[5. split_record]  ─► Persist verified SHA-256 hashes, cut tensors, and max_abs_diff to split.json[span_41](start_span)[span_41](end_span)[span_42](start_span)[span_42](end_span)
