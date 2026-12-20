"""Cola de entrenamientos de la fase 4 en Kaggle: mantiene hasta PARALELO cuadernos corriendo,
descarga la salida de cada uno al terminar y registra todo en cola.log. Reanudable: salta lo ya descargado."""
import subprocess, sys, time, re
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PARALELO = int(sys.argv[1]) if len(sys.argv) > 1 else 2
CONFIGS = sys.argv[2] if len(sys.argv) > 2 else "ABC"
TRABAJOS = [f"{c}:ronda{k}" for k in range(5) for c in CONFIGS]
if len(sys.argv) > 3 and sys.argv[3] == "rep":   # validación cruzada repetida: r1..r9 × k0..4
    TRABAJOS = [f"{c}:r{r}k{k}" for r in range(1, 10) for k in range(5) for c in CONFIGS]
LISTA = len(sys.argv) > 3 and sys.argv[3] == "lista"   # lista explícita: python cola.py 2 ABC lista A:r6k3 B:r6k3 ... (no aplica reservas)
if LISTA: TRABAJOS = sys.argv[4:]
LOG = AQUI / "cola.log"

def log(m):
    linea = f"{time.strftime('%m-%d %H:%M')} {m}"
    print(linea, flush=True)
    with LOG.open("a", encoding="utf-8") as f: f.write(linea + "\n")

def kg(*a):
    r = subprocess.run([sys.executable, "-m", "kaggle", *a], cwd=AQUI, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).strip()

def slug(t): c, p = t.split(":"); return f"bracol-04-{c.lower()}-{p}"
def hecho(t): return any((AQUI / "salidas" / slug(t)[10:]).glob("salida/resumen_*.json"))

def estado(t):
    _, o = kg("kernels", "status", f"jhonatanduranalvear/{slug(t)}")
    m = re.search(r"KernelWorkerStatus\.(\w+)", o)
    return m.group(1) if m else "DESCONOCIDO:" + o[-120:]

def descargar(t):
    d = AQUI / "salidas" / slug(t)[10:]; d.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        kg("kernels", "output", f"jhonatanduranalvear/{slug(t)}", "-p", f"salidas/{slug(t)[10:]}", "--file-pattern", "salida/.*")
        if hecho(t): return True
        time.sleep(60)
    return False

pendientes = [t for t in TRABAJOS if not hecho(t)]
corriendo = {}
for t in list(pendientes):   # al reanudar: adopta los cuadernos que siguen corriendo en Kaggle en vez de relanzarlos
    if (AQUI / slug(t)).exists() and estado(t) in ("RUNNING", "QUEUED"):
        corriendo[t] = time.time(); pendientes.remove(t); log(f"adoptado (ya corría) {t}")
log(f"inicio: {len(pendientes)} pendientes, paralelo={PARALELO}")
while pendientes or corriendo:
    while pendientes and len(corriendo) < PARALELO:
        t = pendientes[0]
        RES = AQUI / "colab_reservados.txt"   # trabajos que corre Colab (una repetición completa por plataforma); se relee cada vez
        if not LISTA and RES.exists() and t.split(":")[1][:2] in RES.read_text(encoding="utf-8").split():
            pendientes.pop(0); log(f"reservado para Colab, se salta {t}"); continue
        subprocess.run([sys.executable, "generar_kernels.py", t], cwd=AQUI, capture_output=True)
        rc, o = kg("kernels", "push", "-p", slug(t))
        if rc == 0 and "successfully pushed" in o:
            corriendo[t] = time.time(); pendientes.pop(0); log(f"lanzado {t}")
        else:
            log(f"no se pudo lanzar {t}: {o[-200:]}")
            if not corriendo: time.sleep(1800 if "quota" in o.lower() else 300)   # cuota semanal agotada: reintenta cada 30 min
            break
    time.sleep(120)
    for t in list(corriendo):
        e = estado(t)
        if e == "COMPLETE":
            ok = descargar(t); log(f"terminado {t} en {(time.time()-corriendo.pop(t))/60:.0f} min; salida {'OK' if ok else 'FALTA'}")
        elif e in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
            corriendo.pop(t); log(f"FALLÓ {t}: {e}")
log("cola vacía")
