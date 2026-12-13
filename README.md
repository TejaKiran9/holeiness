# Holeiness

Android app that detects potholes from a dashboard-mounted phone camera, tags each one with GPS coordinates, and shows them on a map dashboard with clustered counts per region (zoom out = regional totals, zoom in = individual potholes).

## Plan (v1 working model)

1. **Detector model** - Small YOLO (nano) trained on public pothole datasets, int8-quantized and exported to TensorFlow Lite. Benchmarked for on-device speed as well as accuracy.
2. **Android app** (Kotlin, CameraX, TFLite)
   - Samples 3-5 frames/sec at ~320px, GPU/NNAPI delegate where available.
   - Pauses when stationary (<10 km/h), screen-off foreground service, no video recording.
   - Throttles on Android thermal status to avoid overheating.
   - Location tied to frame capture time (interpolated from a GPS ring buffer with speed/bearing), then projected 5-15 m forward based on box position.
   - De-duplicates repeat sightings within ~10 m; stores offline, uploads when online.
   - Optional accelerometer "bump" mode, with the camera confirming.
3. **Backend + dashboard** - Supabase (Postgres/PostGIS) storing reports; web dashboard on OpenStreetMap (MapLibre/Leaflet) with zoom-dependent clustering and merging of reports for the same pothole.
4. **Road test & tuning** - Measure detection accuracy, location error, heat and battery; tune thresholds.

## Layout (planned)

- `model/` - training, export and benchmark scripts
- `android/` - Android app
- `backend/` - database schema and API
- `dashboard/` - web map
