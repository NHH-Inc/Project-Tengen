"""Perception upgrades layered on the tracker's output.

    hindsight   -- re-identify robots after the match, with the whole match as evidence
    deinterlace -- undo broadcast interlacing before reading small text
    multicam    -- fuse several calibrated camera views into one set of field detections
    reid        -- appearance embeddings for keeping tracks on the same robot
    roster_reader -- multiple-choice bumper reading constrained to the match roster (local or LLM)
"""
