AI WEATHER PREDICTOR — RENDER DEPLOYMENT

This package adapts your uploaded Python application for cloud hosting. It retains the existing HTML/CSS/JavaScript interface, Open-Meteo data sources, and XGBoost prediction logic.

PUBLISH IT
1. Sign in to GitHub and create a new repository.
2. Upload these four files to the repository root: app.py, requirements.txt, render.yaml, README.txt.
3. Sign in to Render and choose New -> Blueprint.
4. Connect the GitHub repository. Render reads render.yaml and creates the web service.
5. Wait for deployment. Render will show the public onrender.com address.
6. Share that address; visitors can use the site from phones and computers without running Python locally.

LOCAL TEST
  pip install -r requirements.txt
  python app.py
Then open http://localhost:5000

NOTES
- The service needs outbound internet access for Open-Meteo geocoding, archive, and forecast APIs.
- First prediction for a city can take approximately 20–40 seconds because the application downloads historical weather data and trains XGBoost models.
- Results are educational estimates, not official weather warnings.
- Free hosting availability, sleep behavior, build limits, and resource limits can change. If the build exceeds available memory or time, a larger hosting instance may be required.
- This application does not currently require API keys. Never upload passwords or private credentials.
