# Frame Study

Start the Python detector from the repository root with `python app/app.py`. In a second terminal open this frontend directory, install dependencies with `npm ci`, then run `npm run dev`. Open http://localhost:3000. For a production build use `npm run build` followed by `npm start`.

The server connects to the detector at http://127.0.0.1:7860. Set GRADIO_URL before starting Next.js to use another local service address. For a single-machine presentation, use one Next.js instance and avoid changing models in the older Gradio tab while analyzing because Python shares the active model.

The reference and controlled-edit samples come from the repository panel demo. The edited portrait is a geometric alteration. Both files are intended for demonstrating the workflow.
