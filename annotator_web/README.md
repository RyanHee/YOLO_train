# Semi-automatic annotation tool prototype

This directory provides an interface prototype for validating workflow and interactions; it does not call YOLOE directly.

## Preview

```powershell
python annotator_web\preview_server.py
```

Then open `http://127.0.0.1:8123`.

## Supported prototype interactions

- Draw reference boxes by dragging diagonally.
- Adjust boxes by dragging edges or corners.
- Delete boxes with the button or `Delete`.
- Undo and redo.
- Select classes from a dropdown.
- Rename classes.
- Review results in the review panel.
- Enter the main workflow through “Use as new refer_image”.

## Planned implementation

- FastAPI endpoints for file browsing, image loading, task execution, and saving results.
- Reuse visual prompts and detections-to-label conversion from `YOLOE_grounding_to_yolo.py`.
- Integrate `sample_video_to_images.py` for frame extraction.
- Save session state and annotation revision history.
