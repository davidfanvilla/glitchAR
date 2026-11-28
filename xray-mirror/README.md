# X-ray Mirror

Espejo de rayos X en el navegador: cámara + seguimiento de cara, manos y postura (MediaPipe) + anatomía 3D real (BodyParts3D) fijada a tu cabeza con three.js. Todo se procesa en el dispositivo; no se sube video.

## Cómo abrirlo

La cámara en vivo solo funciona desde una dirección **https://** (o `localhost`). Abrir `index.html` con doble clic no da acceso a la cámara.

- **En la computadora:** dentro de esta carpeta ejecuta `python3 -m http.server 8000` y abre `http://localhost:8000`.
- **En iPhone y iPad:** sube la carpeta completa a un hosting estático con https (GitHub Pages, Netlify Drop, Cloudflare Pages) y abre esa dirección en Safari. Con "Compartir → Agregar a inicio" queda como app.

Sin cámara también funciona con una foto o un video (botón «Usar una foto o un video»).

## Archivos

- `index.html` — interfaz y estilos
- `app.js` — cámara, sincronización, capas, lente, etiquetas y ajuste
- `tracker-worker.js` — detección fuera del hilo de la interfaz, con alternativa por CPU
- `tracking.js` — filtros adaptativos según velocidad y tiempo entre muestras
- `body.js` — cuello, cervicales y cuerpo articulado aproximado
- `lib/` — three.js y MediaPipe Tasks Vision (incluye el .wasm)
- `assets/anatomy.bin` — mallas simplificadas: cráneo, mandíbula, cerebro, músculos, ojos y contorno de la cabeza
- `assets/*.task` — modelos de seguimiento de cara, manos y postura

## Vistas y seguimiento

- **Cara y cuello:** conserva la anatomía BodyParts3D de la cabeza, la mandíbula articulada, las manos y las lentes. La alineación automática corrige el encaje usando puntos del rostro; los ajustes manuales siguen disponibles. Para ver cervicales y músculos del cuello deben detectarse la cara y ambos hombros.
- **Cuerpo completo:** muestra una representación aproximada de costillas, columna, pelvis, brazos y piernas, con capas de huesos y músculos. Utiliza 33 puntos de postura, respeta las articulaciones y oculta los segmentos sin referencias visibles. El encuadre muestra toda la imagen sin recortar los pies y se desactiva la lente en esta vista.
- El cuerpo es geometría generada, **no** un nuevo conjunto BodyParts3D de cuerpo completo. No tiene la misma precisión anatómica ni el mismo detalle que la cabeza. Si la cara o las manos quedan demasiado pequeñas o de perfil y dejan de detectarse, sus modelos se ocultan.
- La imagen de cámara/video y la anatomía se presentan con el mismo fotograma analizado. El procesamiento usa un Web Worker cuando el navegador lo admite; si falla, continúa en el hilo principal. La frecuencia real depende del dispositivo, la luz y los modelos activos.
- Las fotos y los videos importados se muestran completos. Las etiquetas, los mensajes y los controles están en español.
- El modelo corporal **Pose Landmarker Full, float16, versión 1** se descarga de `storage.googleapis.com/mediapipe-models` al activar el seguimiento del cuello o del cuerpo. Requiere conexión para esa descarga; las imágenes permanecen en el dispositivo. Si falla, se puede reintentar sin perder cara y manos.

Diagnóstico: `?cpu=1` fuerza CPU; `?worker=0` permite comprobar la alternativa sin Worker. `?debug=1` expone el estado de desarrollo en `window.__xray`. El parámetro existente `?src=URL` admite una imagen de prueba.

## Validación

Ejecuta desde la raíz del repositorio:

```sh
node --test xray-mirror/tests/tracking.test.mjs
node --check xray-mirror/app.js
node --check xray-mirror/body.js
node --check xray-mirror/tracker-worker.js
```

Las pruebas comprueban estabilidad del filtro, respuesta al movimiento, reinicio tras una pérdida, coherencia entre frecuencias de muestreo, proyección de articulaciones y ocultación de segmentos ocluidos. La validación visual utiliza fotos y video sintético con desplazamiento; no sustituye una prueba de movimientos reales con la cámara de cada dispositivo.

Documentación de los modelos: [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js) y [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js). Los puntos canónicos de alineación proceden de [MediaPipe Face Geometry](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj).

## Créditos y licencias

- Anatomía: BodyParts3D, © The Database Center for Life Science, licensed under CC Attribution-Share Alike 2.1 Japan. Las mallas de `anatomy.bin` son una versión simplificada y se comparten bajo la misma licencia.
- MediaPipe Tasks Vision y sus modelos: Apache 2.0 (Google).
- three.js: MIT.

No es una herramienta médica: muestra dónde suelen estar las estructuras, no es un escaneo de la persona.

Los 27 huesos de la mano proceden de BodyParts3D 4.3, © The Database Center for Life Science, bajo [CC BY-SA 2.1 Japón](https://creativecommons.org/licenses/by-sa/2.1/jp/). La adaptación en `assets/hand-atlas.json` conserva esa licencia. Las mallas se normalizaron en ejes de articulación para seguir los dedos y se reflejan para la mano contraria. Cada campo `id` identifica la malla FJ de [la colección de origen](https://github.com/olivercase/body_parts_3d_api/tree/fd527e6f4daf732fd814314d9257df5877b844bc/meshes).
