import torch

def get_final_indices(topk_indices, timestamps, attn_weights, interval=20.0, max_frames=256):
    if len(topk_indices) <= max_frames:
        selected_timestamps = [timestamps[x] for x in topk_indices]
        return selected_timestamps, topk_indices
    
    frame_info = [(idx, timestamps[idx], attn_weights[idx]) for i, idx in enumerate(topk_indices)]
    selected_indices, selected_timestamps = [], []
    decay_ratio = 0.5

    while len(selected_indices) < max_frames:
        for idx, ts, attn in frame_info:
            if idx in selected_indices:
                continue
            if all(abs(ts - existing_ts) >= interval for existing_ts in selected_timestamps):
                selected_indices.append(idx)
                selected_timestamps.append(ts)
                if len(selected_indices) >= max_frames:
                    break
        interval *= decay_ratio

    return selected_timestamps, selected_indices


def tass_sampling(timestamps, attn_weights, topk=None, max_frames=256):
    # FIX: Calculate dynamic topk if it is None (or if it was passed as not None, per original logic)
    # We use 'if topk is None' to handle the default case from demo.py
    if topk is None:
        length = len(attn_weights)
        if length > 0:
            trg = sum(attn_weights) / length
            # Calculate count of frames with above-average attention
            topk = len([x for x in attn_weights if x > trg]) 
        else:
            topk = max_frames

    # Ensure topk is at least 1 to prevent errors
    if topk < 1:
        topk = 1

    up = max_frames * 4
    topk = min(topk, up)
    
    attn_weights = torch.tensor(attn_weights)
    
    # Safety check: k cannot be larger than the number of available weights
    if topk > len(attn_weights):
        topk = len(attn_weights)

    topk_indices = torch.topk(attn_weights, k=topk).indices.tolist()
    selected_timestamps, selected_indices = get_final_indices(topk_indices, timestamps, attn_weights, interval=20, max_frames=max_frames)
    selected_timestamps = sorted(selected_timestamps)
    return selected_timestamps, selected_indices