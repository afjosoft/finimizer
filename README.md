# Finimizer

Optimizador de aletas trapezoidales para cohetes, usando [OpenRocket](https://openrocket.info) como motor de simulación a través de [orlab](https://pypi.org/project/orlab/).

Dado un cohete modelado en OpenRocket, Finimizer busca la geometría de aletas que deja el apogeo lo más cerca posible del objetivo, cumpliendo restricciones de estabilidad, velocidad de salida del riel y flutter. Los valores por defecto siguen la IREC DTEG (Design, Test & Evaluation Guide).

## Requisitos

- Python 3.10 o superior
- JDK 17 o 21
- OpenRocket 24.12 o 23.09 (orlab descarga el jar)

## Instalación

```bash
git clone <url-del-repo>
cd finimizer
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m orlab fetch
```

## Preparar el archivo de OpenRocket

1. El cohete debe tener un set de **aletas trapezoidales** dentro de un fuselaje (body tube).
2. Configura en OpenRocket lo que Finimizer **no** optimiza: material de las aletas, perfil del borde, filetes, pestaña, motor, riel y condiciones de lanzamiento. Para la DTEG, la simulación debe ir **sin viento** (10.2.3), con el ángulo de lanzamiento entre 4° y 8° desde la vertical (84° ± 2° de elevación, 10.1.1) y con el largo **efectivo** del riel: 17 ft (5.18 m) menos la distancia del botón superior al fondo del cohete (5.3.2). Finimizer avisa si algo de esto no cuadra.
3. Quita los *overrides* de masa y CG del cohete y de las aletas; si no, los cambios de geometría no afectan la masa.
4. Verifica la conexión:

```bash
python prueba_conexion.py mi_cohete.ork
```

## Uso

```bash
python finimizer.py explorar  mi_cohete.ork   # muestreo del espacio de diseño
python finimizer.py optimizar mi_cohete.ork   # evolución diferencial + refinamiento
python finimizer.py completo  mi_cohete.ork   # explora y optimiza desde los mejores (recomendado)
```

| Modo | Para qué sirve |
|---|---|
| `explorar` | Ver si hay diseños factibles y qué restricción manda |
| `optimizar` | Encontrar el diseño óptimo |
| `completo` | Diseño final: explora y luego optimiza desde los mejores diseños |

El programa pide los parámetros de diseño (Enter = valor por defecto):

- Apogeo objetivo [m]
- Si se permite vuelo supersónico (por defecto **no**: Mach < 1 pasa a ser una restricción)
- Estabilidad en % del largo del cohete: mínima desde el lanzamiento hasta el burnout (si se permite vuelo supersónico, una para cada régimen), máxima al lanzamiento y máxima durante el vuelo (hasta el apogeo).
- Velocidad mínima de salida del riel [m/s] (por defecto 25)
- Factor de seguridad mínimo contra flutter (criterio propio, por defecto 1.5; la DTEG solo pide reportar la velocidad de flutter)
- Espesor mínimo y máximo de las aletas [mm] (obligatorios)
- Cuerda raíz máxima [mm] (opcional; Enter = automático, 2.5 D o 90 % del fuselaje)
- Cuerda punta mínima [mm] y ángulos mínimo y máximo de flecha del borde de ataque [°] (opcionales). Con ángulo mínimo, la envergadura máxima se reduce si hace falta para que la aleta quepa en el fuselaje.
- Material de las aletas (define el módulo de cortante G para el flutter)
- Número de aletas (3 o 4, entero)

## Variables de diseño

Cuerda raíz, cuerda punta, envergadura (altura de cada aleta, al menos 0.8 calibres del tubo más grande del cohete, DTEG 10.2.4), flecha, espesor y posición de las aletas a lo largo del fuselaje (como máximo 1 calibre adelante del fondo del fuselaje). Toda combinación es geométricamente válida: la punta nunca sobresale del final del fuselaje. Además, el ángulo interior de la raíz en el borde de fuga nunca es menor que el del borde de ataque (equivale a flecha ≥ (cuerda raíz − cuerda punta)/2). La cuerda punta es siempre menor que la raíz: como mucho el 90 % (`RAZON_PUNTA_MAX`).

## Resultados

- `<modo>_aletas.csv`: todos los diseños evaluados.
- `<archivo>_finimized.ork`: copia del cohete con el mejor diseño aplicado.
- En pantalla: el mejor diseño, o el mejor disponible con las restricciones que incumple, y avisos si el apogeo no es alcanzable o si alguna variable quedó en el límite de su rango.

## Valores por defecto (IREC DTEG 2027 REV P1)

| Parámetro | Valor | Sección |
|---|---|---|
| Estabilidad mínima (lanzamiento → burnout) | 7.5 % del largo (subsónico) / 10 % (supersónico) | 10.2.1 |
| Estabilidad máxima | 18 % del largo al lanzamiento / 25 % durante el vuelo | 10.3.1 |
| Altura mínima de aleta | 0.8 calibres del tubo más grande | 10.2.4 |
| Velocidad de salida del riel | 25 m/s | 5.3.1 |
| Factor de seguridad de flutter | 1.5 (criterio propio; la DTEG solo pide calcularlo y reportarlo) | 8.2.2 |

Tomados de la DTEG 2027 REV P1 (vigente desde el 15 de octubre de 2026). Verificar contra la versión vigente.

La estabilidad en % se calcula como calibres × diámetro de referencia de OpenRocket / largo total del cohete. El resultado muestra los dos valores, en % y en calibres, y también la velocidad de flutter en el punto crítico y el G usado, que la DTEG pide reportar (8.2.2 y 8.2.3).

## Limitaciones

- **Flutter:** se estima con la fórmula de NACA TN 4197 (forma de Apogee *Peak of Flight* #291). Supone una placa plana de material isotrópico y no considera la flecha. Sirve como filtro de diseño; el diseño final debe verificarse con un método más completo y, si es posible, con ensayos.
- **Módulo de cortante G:** los valores del menú son aproximados. Usar datos medidos del laminado real.
- **Aerodinámica:** la de OpenRocket es aproximada en régimen transónico y supersónico; validar con otra herramienta si el cohete supera Mach ~0.9.
- **Componentes del catálogo:** OpenRocket sin interfaz gráfica no carga referencias a la base de datos de componentes (*presets*). Finimizer las quita en una copia temporal; las medidas se conservan.