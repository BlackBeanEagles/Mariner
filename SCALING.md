# Scaling answers

## 1. Twenty cameras

20 × 10 = 200 frames/s. The measured ONNX mean was 30.11 ms/frame on an i7-13700HX, batch one, eight inference threads. One serial worker delivers about 33.2 frames/s. At full utilization, 200 × 0.03011 = 6.022 worker equivalents, so round up to seven workers. Budgeting eight dedicated cores each gives 56 cores, or nine workers and 72 cores at 70% target utilization. This conservative allocation assumes the same latency under contention and continuous thread use. Threads are not measured core-seconds. The benchmark used decoded 1278 × 958 images letterboxed to 640 square. I assume comparable time for 640 × 480 inputs and would load-test decode, queues, memory and p95 latency.

Sampling at 5 fps halves demand but can miss objects visible for less than 200 ms. Running a full detector every third frame with tracking between passes cuts detection demand to about 67 fps plus tracking, but new obstacles can wait 200 ms for the next detection and tracks can drift in glare.

## 2. Sharper cameras

Use four overlapping 1024 × 608 crops from 1920 × 1080 with origins at x = 0 or 896 and y = 0 or 472. That gives 128 pixels of horizontal overlap and 136 vertically. Letterbox each to 640 square and merge detections in original coordinates with a second NMS. A 12-pixel buoy would span about 7.5 pixels instead of four under full-frame resizing. This matters because only 23 of 90 small targets were found on Split B at 0.25 confidence.

Four serial passes cost roughly 4 × 30.11 = 120.44 ms/frame plus cropping and merging, below 8.4 fps per worker. This is an estimate. Tiling changes context and can split objects or suppress nearby buoys. Compare small-target recall at fixed precision, duplicate boxes and p95 latency on held-out high-resolution trips before spending on retraining.

## 3. A new harbour

Group the 100,000 frames by trip and remove near duplicates within each group. Reserve distinct trips before inspecting scores. Spend 200 labels on a time-stratified random test set and 100 on separate validation trips. From the remaining trips choose 350 diverse scenes across weather, light and shoreline, 200 uncertain or temporally inconsistent predictions and 150 apparently empty frames. That totals 1,000. Empty predictions matter because confidence sampling alone misses confident false negatives.

Fine-tune with a mix of old training images and the 700 new training examples. Lock thresholds and checkpoint choice using validation only. Compare both models on the same untouched new test trips and the original 72 Split B frames. Report paired differences in mAP50, small-target recall and false alarms per frame, with intervals from resampling trips. Predeclare a two-point maximum acceptable drop in old mAP50 and recall. If the lower confidence bounds cross that margin, keep the previous model and collect more trips. Four original test sequences give weak evidence for non-regression.

## 4. A slowly fouling lens

Record per-camera five-minute aggregates of decoded frame rate, exposure, contrast, Laplacian variance, saturation, stationary hazy regions, detections per frame, score quantiles, small-box fraction, empty-frame rate and model version. Compare like daylight, route and sea conditions using a clean-lens baseline. Exclude outages. At 10 fps each window contains about 3,000 frames.

As initial thresholds, flag three consecutive windows with sharpness below 70% of the matched clean median and detections below 60% of normal. Also alert on a seven-day downward sharpness trend exceeding 20%, even with stable count. Keep the reference fixed between cleanings so drift cannot redefine normal. Tune using recorded clean clips and simulated blur.

Check a neighboring camera and weather to distinguish spray from fog or empty water. Request inspection and cleaning, then verify recovery. Mark the feed degraded until cleared. Missing labels prevent direct estimates of live recall. A drop in counts alone cannot establish detector failure.

## 5. Air-gapped installation

On a connected staging machine, build and test the Linux AMD64 service and pull the exact Nginx image. Retain immutable release tags. Export both with docker image save. Include an offline Compose file with image references only, no build and pull_policy set to never, plus gateway configuration, static UI, ONNX graph, export metadata, test inputs and expected results. Python dependencies are installed inside the image. Include a pinned Linux wheelhouse for offline repairs using pip with --no-index and --find-links.

Hash every file in a manifest and sign it with the release key. Transfer via approved scanned media. Verify the signature against a separately provisioned trusted public key, then verify all hashes before docker image load. Start with docker compose up -d --no-build --pull never. Test readiness, model hash, image boxes and video decoding.

Three months later repeat with the new graph and matching metadata in a versioned image. Compare on archived labeled trips and smoke inputs in parallel on a separate port. Retain the old images and configuration. Switch back to the previous release and repeat checks if accuracy, latency or health regresses.

