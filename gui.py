import sys
import numpy as np
import subprocess
# import sqlite3  # no usado directamente
import datetime
# uuid y webbrowser no usados tras desactivar QR
# import uuid
# import webbrowser
import os
import time
# random no usado (se usa numpy.random)
# import random
# QR deshabilitado temporalmente
# import qrcode

import matplotlib
# Para la ventana principal usaremos el backend "Agg" (no interactivo) en la GUI principal
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QWidget, QProgressBar, QTableWidget, QTableWidgetItem,
    QFrame, QLineEdit, QSpinBox, QMessageBox, QDialog, QFileDialog, QCheckBox
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer
from PyQt5.QtGui import QFont, QPixmap, QColor

import mne
from pylsl import StreamInfo, StreamOutlet, StreamInlet, resolve_byprop
from scipy.signal import welch, butter, filtfilt

from database import Database

# import threading  # no usado

###############################################################################
# CONFIGURACIONES GLOBALES
###############################################################################
FS = 250
BUFFER_SIZE = 100

LOWCUT = 1.0
HIGHCUT = 50.0
ORDER = 5

###############################################################################
# FUNCIONES DE FILTRO Y PSD
###############################################################################
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    # Si los datos son muy pocos, se lanza un error controlado
    if len(data) < max(len(b), len(a)) * 3:
        raise ValueError("Not enough data to apply filter. Accumulate more samples.")
    y = filtfilt(b, a, data, axis=0)
    return y

def calcular_psd(data, fs=250, nperseg=125):
    try:
        if len(data) < nperseg:
            print(f"[DEBUG-PSD] Data too short: {len(data)} < {nperseg}")
            return [0, 0.1, 0.1, 0]
            
        actual_nperseg = nperseg
        
        freqs, psd = welch(data, fs=fs, nperseg=actual_nperseg)
        
        print(f"[DEBUG-PSD] Frequency resolution: {fs/actual_nperseg:.2f} Hz")
        
        delta_mask = (freqs >= 1) & (freqs < 4)
        theta_mask = (freqs >= 4) & (freqs < 8)
        alpha_mask = (freqs >= 8) & (freqs < 13)
        beta_mask = (freqs >= 13) & (freqs < 30)
        
        print(f"[DEBUG-PSD] Puntos en delta: {np.sum(delta_mask)}")
        print(f"[DEBUG-PSD] Puntos en theta: {np.sum(theta_mask)}")
        print(f"[DEBUG-PSD] Puntos en alpha: {np.sum(alpha_mask)}")
        print(f"[DEBUG-PSD] Puntos en beta: {np.sum(beta_mask)}")
        
        delta = np.mean(psd[delta_mask]) if np.any(delta_mask) else 0.01
        theta = np.mean(psd[theta_mask]) if np.any(theta_mask) else 0.1
        alpha = np.mean(psd[alpha_mask]) if np.any(alpha_mask) else 0.1
        beta = np.mean(psd[beta_mask]) if np.any(beta_mask) else 0.01
        
        print(f"[DEBUG-PSD] Valores finales: delta={delta}, theta={theta}, alpha={alpha}, beta={beta}")
        
        return [delta, theta, alpha, beta]
    except Exception as e:
        print(f"[DEBUG-PSD] Error en calcular_psd: {e}")
        return [0.01, 0.1, 0.1, 0.01]

def calcular_indice_relajacion(psd_values):
    """Calcula el índice de relajación basado en la relación theta/alpha."""
    try:
        if len(psd_values) < 3:
            print("[DEBUG] PSD values too short:", psd_values)
            return 0
        theta = psd_values[1]
        alpha = psd_values[2]
        print(f"[DEBUG] calcular_indice_relajacion: theta = {theta}, alpha = {alpha}")
        if alpha <= 0.0001:
            print("[DEBUG] Alpha value is too low (<= 0.0001). Using minimum value 0.0001.")
            alpha = 0.0001
        ratio = theta / alpha
        # Normalizar entre 0 y 1 (asumiendo que los valores típicos están entre 0.1 y 5.0)
        raw_normalized = min(10.0, max(0.1, ratio))
        normalized = (raw_normalized - 0.1) / 9.9   # escalado a [0, 1]
        print(f"[DEBUG] Relaxation index calculado = {normalized} (ratio original = {ratio})")
        return normalized * 10
    except Exception as e:
        print(f"[DEBUG] Error en calcular_indice_relajacion: {e}")
        return 0.5  # Valor por defecto en caso de error (0.5 en escala 0-1)

###############################################################################
# STREAM DE TRIGGERS
###############################################################################
info_trig = StreamInfo('neuro_vr_triggers', 'Markers', 1, 0, 'string', 'myuid43536')
trigger_outlet = StreamOutlet(info_trig)

###############################################################################
# VISUALIZATION THREAD
###############################################################################
class VisualizationThread(QThread):
    topomap_update = pyqtSignal(np.ndarray)
    
    def __init__(self):
        super().__init__()
        self.running = True
        self.data = None
        self.last_update_time = 0
        
    def update_data(self, new_data):
        self.data = new_data
        
    def run(self):
        while self.running:
            if self.data is not None:
                current_time = time.time()
                if current_time - self.last_update_time > 0.5:
                    self.topomap_update.emit(self.data)
                    self.last_update_time = current_time
            self.msleep(100)

    def stop(self):
        self.running = False

###############################################################################
# TOPOMAP WIDGET
###############################################################################
class TopomapWidget(FigureCanvas):
    def __init__(self, parent=None, num_channels=8):
        self.num_channels = num_channels
        self.eeg_channels = ["F3", "Fz", "F4", "C3", "C4", "P3", "Pz", "P4"][:self.num_channels]
        ch_types = ["eeg"] * self.num_channels
        self.info = mne.create_info(ch_names=self.eeg_channels, sfreq=FS, ch_types=ch_types)
        montage = mne.channels.make_standard_montage('standard_1020')
        self.info.set_montage(montage)

        self.data = np.zeros((self.num_channels, 1))
        self.fig, self.ax = plt.subplots(figsize=(5, 5))
        super().__init__(self.fig)
        self.setParent(parent)
        self.draw_topomap(self.data)

    def draw_topomap(self, data_array):
        self.ax.clear()
        evoked = mne.EvokedArray(data_array, self.info, tmin=0)
        evoked.plot_topomap(times=[0], axes=self.ax, time_format="",
                            cmap="Spectral_r", colorbar=False, show=False)
        self.ax.set_title("EEG Topomap")
        self.draw()

    def update_data(self, ch_values):
        try:
            # Convertir a array numpy
            values = np.array(ch_values)
            
            # Si los valores son menos que los canales necesarios, rellenar con ceros
            if len(values) < self.num_channels:
                values = np.pad(values, (0, self.num_channels - len(values)), 'constant')
            # Si son más, truncar al número necesario
            elif len(values) > self.num_channels:
                values = values[:self.num_channels]
            
            # Reshape para el formato correcto
            arr = values.reshape(self.num_channels, 1)
            self.draw_topomap(arr)
        except Exception as e:
            print(f"[DEBUG] Error en update_data del TopomapWidget: {e}")
            # En caso de error, usar datos en cero
            self.draw_topomap(np.zeros((self.num_channels, 1)))

###############################################################################
# HILO CARRUSEL (ZenSyncThread)
###############################################################################
class SimulatedStreamGenerator:
    def __init__(self, num_channels=8):
        self.num_channels = num_channels
        self.base_frequencies = {
            'delta': 2,    # 1-4 Hz
            'theta': 6,    # 4-8 Hz
            'alpha': 10,   # 8-13 Hz
            'beta': 20     # 13-30 Hz
        }
        self.time = 0
        self.fs = 250  # Sample rate matching AURA
        self.dt = 1.0 / self.fs

    def generate_sample(self):
        """Generate a simulated EEG sample with realistic frequency components"""
        sample = np.zeros(self.num_channels)
        
        # Add frequency components with random phase and amplitude
        for channel in range(self.num_channels):
            # Base signal
            for band, freq in self.base_frequencies.items():
                amplitude = np.random.uniform(0.5, 2.0)
                phase = np.random.uniform(0, 2 * np.pi)
                sample[channel] += amplitude * np.sin(2 * np.pi * freq * self.time + phase)
            
            # Add some noise
            sample[channel] += np.random.normal(0, 0.1)
        
        self.time += self.dt
        return sample

class SimulatedInlet:
    def __init__(self, num_channels=8):
        self.generator = SimulatedStreamGenerator(num_channels)
        self.num_channels = num_channels

    def pull_sample(self, timeout=0.0):
        time.sleep(0.004)  # Simulate realistic sampling rate (250 Hz)
        return self.generator.generate_sample().tolist(), time.time()

class ZenSyncThread(QThread):
    status_message = pyqtSignal(str)
    progress_update = pyqtSignal(int)
    partial_result = pyqtSignal(int, float)
    final_results = pyqtSignal(list, int)
    topomap_data = pyqtSignal(list)
    
    # Duraciones configurables de videos
    DURACION_VIDEOS_EXTREMOS = 15
    DURACION_VIDEOS_CENTRALES = 15  
    DURACION_VIDEO_GANADOR = 15  
    PAUSA_ENTRE_VIDEOS = 3
    
    def __init__(self, num_channels=8):
        super().__init__()
        self.num_channels = num_channels
        self.running = True
        self.buffer = []
        self.videos_avg = [0] * 7
        self.winner_index = -1
        self.use_simulation = False
        
        # Ajustar parámetros de procesamiento
        self.downsampling_factor = 2  # Cambiado de 4 a 2
        self.max_buffer_size = 100    # Cambiado de 250 a 100
        self.processing_batch_size = 15  # Cambiado de 30 a 15
        self.batch_buffer = []
        self.current_eng_values = []

    def stop(self):
        self.running = False

    def run(self):
        try:
            if not self.use_simulation:
                self.status_message.emit("[ZenSync] Buscando stream 'AURA_Filtered'...")
                use_simulation = False
            else:
                self.status_message.emit("[ZenSync] Iniciando en modo simulación...")
                use_simulation = True
            
            # Configurar el trigger outlet
            try:
                global trigger_outlet
                if 'trigger_outlet' not in globals() or trigger_outlet is None:
                    self.status_message.emit("[ZenSync] Creando nuevo trigger outlet...")
                    info = StreamInfo('ZenSync_Triggers', 'Markers', 1, 0, 'string', 'trigger_id')
                    trigger_outlet = StreamOutlet(info)
                time.sleep(1)
                trigger_outlet.push_sample(["Scene_Start"])
                self.status_message.emit("[ZenSync] Trigger outlet configurado correctamente")
            except Exception as e:
                self.status_message.emit(f"[ZenSync] Error configurando trigger outlet: {str(e)}")
                class DummyOutlet:
                    def push_sample(self, sample):
                        print(f"[TRIGGER SIMULADO]: {sample[0]}")
                trigger_outlet = DummyOutlet()
            
            if not self.use_simulation:
                # Código existente para buscar stream real
                stream_found = False
                streams = None
                timeout_seconds = 5.0
                start_time = datetime.datetime.now()
                
                while (datetime.datetime.now() - start_time).total_seconds() < timeout_seconds and self.running:
                    try:
                        streams = resolve_byprop('name', 'AURA_Filtered')
                        if streams:
                            self.status_message.emit("[ZenSync] Stream 'AURA_Filtered' encontrado.")
                            stream_found = True
                            break
                    except Exception as e:
                        self.status_message.emit(f"[ZenSync] Error buscando stream: {str(e)}")
                    self.msleep(100)
                
                if not stream_found:
                    self.status_message.emit("[ZenSync] Stream no encontrado. Cambiando a simulación.")
                    use_simulation = True
            
            # Crear inlet apropiado
            if use_simulation:
                inlet = SimulatedInlet(self.num_channels)
                self.status_message.emit("[ZenSync] Stream simulado creado correctamente.")
            else:
                try:
                    inlet = StreamInlet(streams[0])
                    sample, timestamp = inlet.pull_sample(timeout=1.0)
                    if not sample:
                        self.status_message.emit("[ZenSync] No se recibieron datos. Cambiando a simulación.")
                        inlet = SimulatedInlet(self.num_channels)
                except Exception as e:
                    self.status_message.emit(f"[ZenSync] Error conectando al stream real: {str(e)}")
                    inlet = SimulatedInlet(self.num_channels)
            
            max_avg = -1
            max_idx = -1

            for i in range(5):
                if not self.running:
                    break

                dur = self.DURACION_VIDEOS_CENTRALES
                self.status_message.emit(f"[ZenSync] Configurando video {i+1} con duración {dur}s")

                # Enviar trigger de inicio de video y fadein
                try:
                    time.sleep(0.5)
                    trigger_outlet.push_sample([f"Start_video_{i+1}"])
                    time.sleep(0.5)
                    trigger_outlet.push_sample(["fadein"])
                    self.status_message.emit(f"[ZenSync] Video {i+1} iniciado con fadein")
                except Exception as e:
                    self.status_message.emit(f"[ZenSync] Error en trigger: {str(e)}")

                start_time = datetime.datetime.now()
                self.current_eng_values = []
                sample_count = 0

                while self.running:
                    elapsed = (datetime.datetime.now() - start_time).total_seconds()
                    if elapsed >= dur:
                        self.status_message.emit(f"[ZenSync] Video {i+1} completado: {elapsed:.1f}s / {sample_count} muestras")
                        break

                    if sample_count % 5 == 0:
                        QApplication.processEvents()

                    try:
                        sample, timestamp = inlet.pull_sample(timeout=0.001)
                        if not sample:
                            self.msleep(1)
                            continue
                        # Imprimir datos cada 100 muestras para debug
                        if sample_count % 100 == 0:
                            print(f"[DEBUG] Muestra {sample_count}: {sample[:3]}... (primeros 3 canales)")
                        
                        sample_count += 1
                        if sample_count % self.downsampling_factor != 0:
                            continue
                        self.batch_buffer.append(sample[:self.num_channels])
                        if len(self.batch_buffer) >= self.processing_batch_size:
                            self._process_batch()
                            if len(self.batch_buffer) > 0:
                                self.topomap_data.emit(self.batch_buffer[-1])
                            self.batch_buffer = []
                        self.msleep(1)
                    except Exception as e:
                        if sample_count % 100 == 0:
                            self.status_message.emit(f"[ZenSync] Error leyendo muestra: {str(e)}")
                        self.msleep(1)
                    
                    if not self.running:
                        self.status_message.emit("[ZenSync] Procesamiento interrumpido.")
                        break

                # Calcular y emitir el resultado parcial para este video
                video_avg = np.mean(self.current_eng_values) if self.current_eng_values else 0
                self.videos_avg[i] = video_avg
                self.partial_result.emit(i, video_avg)
                self.status_message.emit(f"[ZenSync] Video {i+1} -> avg: {video_avg:.3f} (de {len(self.current_eng_values)} muestras)")
                
                # Al terminar el video, enviar fadeout y score
                try:
                    trigger_outlet.push_sample(["fadeout"])
                    time.sleep(1)
                    
                    score_trigger = f"video_{i+1}_score:{video_avg:.3f}"
                    trigger_outlet.push_sample([score_trigger])
                    self.status_message.emit(f"[ZenSync] Video {i+1} completado, score: {video_avg:.3f}")
                except Exception as e:
                    self.status_message.emit(f"[ZenSync] Error en trigger final de video: {str(e)}")

                # Actualizar progreso
                prog = int(((i+1) / 5) * 100)
                self.progress_update.emit(prog)
                self.status_message.emit(f"[ZenSync] Pausa entre videos ({i+1} -> {i+2 if i<4 else 'fin'})")
                pausa_ms = int(self.PAUSA_ENTRE_VIDEOS * 1000)
                pausa_steps = max(1, pausa_ms // 50)
                for _ in range(pausa_steps):
                    if not self.running:
                        break
                    self.msleep(pausa_ms // pausa_steps)

            if not self.running:
                self.status_message.emit("[ZenSync] Carrusel interrumpido.")
                self.final_results.emit([0] * 7, -1)
                return

            max_avg = max(self.videos_avg[:5])  # Solo considerar los primeros 5 videos
            max_idx = self.videos_avg[:5].index(max_avg)

            self.winner_index = max_idx
            self.status_message.emit(f"[ZenSync] Determinando ganador: MaxIdx = {max_idx+1 if max_idx >= 0 else -1}, MaxAvg = {max_avg:.3f}")
            
            # Enviar trigger de resultados
            try:
                trigger_outlet.push_sample(["video_results"])
                self.status_message.emit("[ZenSync] Resultados enviados")
                time.sleep(1)

                # Reproducir video ganador
                if 0 <= max_idx < 5:
                    trigger_outlet.push_sample([f"Start_video_{max_idx + 1}"])
                    self.status_message.emit(f"[ZenSync] Iniciando video ganador {max_idx + 1}")
                    time.sleep(0.5)  # Pequeña pausa antes del fadein
                    
                    # Enviar fadein
                    trigger_outlet.push_sample(["fadein"])
                    self.status_message.emit(f"[ZenSync] Reproduciendo video ganador {max_idx + 1}")
                    
                    # Esperar duración del video ganador
                    time.sleep(self.DURACION_VIDEO_GANADOR)
                    
                    # Agregar fadeout (descomentar)
                    trigger_outlet.push_sample(["fadeout"])
                    time.sleep(1.5)
                    
                    # Finalizar sesión
                    trigger_outlet.push_sample(["end_session:zensync"])
                    self.status_message.emit("[ZenSync] Sesión finalizada")
            except Exception as e:
                self.status_message.emit(f"[ZenSync] Error en secuencia final: {str(e)}")

            self.final_results.emit(self.videos_avg, max_idx)

        except Exception as e:
            print(f"Error in ZenSync thread: {e}")
            self.status_message.emit(f"[ZenSync] Error crítico: {str(e)}")
            self.running = False
            self.final_results.emit([0] * 7, -1)

    def _process_batch(self):
        """Procesa un lote completo de muestras con manejo de excepciones mejorado."""
        try:
            # Reducir el mínimo de muestras necesarias para procesar
            if len(self.batch_buffer) < 5:  # Cambiado de 10 a 5
                print("[DEBUG] Insufficient batch size for processing.")
                return

            self.buffer.extend(self.batch_buffer)
            if len(self.buffer) > self.max_buffer_size:
                self.buffer = self.buffer[-self.max_buffer_size:]

            # Reducir el tamaño mínimo del buffer para el análisis espectral
            if len(self.buffer) < 50:  # Cambiado de 125 a 50
                print(f"[DEBUG] Buffer size ({len(self.buffer)}) insufficient for processing.")
                return

            try:
                rawdata = np.array(self.buffer)
                channel_data = rawdata[:, 6]  # Pz es típicamente mejor para alpha/theta
                print(f"[DEBUG] Processing channel Pz: mean={np.mean(channel_data):.3f}, std={np.std(channel_data):.3f}")
                
                filtered = butter_bandpass_filter(channel_data, LOWCUT, HIGHCUT, FS, ORDER)
                
                if filtered.size == 0 or np.isnan(filtered).any():
                    print("[DEBUG] Invalid filtered data")
                    return
                
                # Reducir el tamaño de la ventana para el análisis espectral
                nperseg = min(len(filtered), 50)  # Cambiado de 125 a 50
                print(f"[DEBUG] Using nperseg = {nperseg} for spectral analysis")
                
                psd_vals = calcular_psd(filtered, FS, nperseg)
                if len(psd_vals) == 0:
                    print("[DEBUG] Empty PSD values, using default values.")
                    self.current_eng_values.append(0.5)  # Cambiado de 1.0 a 0.5 para un valor más neutral
                    return

                relax_idx = calcular_indice_relajacion(psd_vals)
                if np.isnan(relax_idx) or np.isinf(relax_idx):
                    relax_idx = 0.5
                else:
                    relax_idx = min(1.0, max(0.0, relax_idx))
                
                self.current_eng_values.append(relax_idx)
                print(f"[DEBUG] Batch processed: relax_idx={relax_idx:.3f}, total_samples={len(self.current_eng_values)}")
                
            except Exception as e:
                print(f"[DEBUG] Error processing batch: {e}")
                self.current_eng_values.append(0.5)
        except Exception as e:
            print(f"[DEBUG] General error in _process_batch: {e}")
            self.current_eng_values.append(0.5)

###############################################################################
# VENTANA QR
###############################################################################
"""
QR deshabilitado temporalmente: se eliminó la clase QRWindow.
"""

###############################################################################
# VENTANA PRINCIPAL
###############################################################################
class MainWindow(QMainWindow):
    DURACION_VIDEO_GANADOR = 15  # Same duration as in ZenSyncThread
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Immersive Relaxation Hub")
        
        # Set default paths
        self.relaxation_vr_path = "C:/Users/mirai/OneDrive/Desktop/EXPOOSAKA_GUI/RelaxationVR/RelaxationVR.exe"
        self.aura_path = "C:/Users/mirai/OneDrive/Desktop/Aura.lnk"
        
        matplotlib.use('Agg')
        self.fig, self.ax = plt.subplots(figsize=(8, 6), facecolor='none', dpi=60)
        self.canvas = FigureCanvas(self.fig)
        self.ax.set_title("ZenSync Progress (Videos 1..5)")
        self.ax.set_xlabel("Video")
        self.ax.set_ylabel("Relax Index")
        self.ax.grid(True)
        
        self.topomap_widget = TopomapWidget(self)
        
        self.table_frame = QFrame()
        table_layout = QVBoxLayout(self.table_frame)
        
        self.table_resultados = QTableWidget()
        self.table_resultados.setRowCount(5)
        self.table_resultados.setColumnCount(2)
        self.table_resultados.setHorizontalHeaderLabels(["Video", "Score"])
        for i in range(5):
            self.table_resultados.setItem(i, 0, QTableWidgetItem(f"Video {i+1}"))
        self.table_resultados.setMinimumWidth(200)
        self.table_resultados.horizontalHeader().setStretchLastSection(True)
        self.table_resultados.setEditTriggers(QTableWidget.NoEditTriggers)
        table_layout.addWidget(self.table_resultados)
        
        self.main_layout = QHBoxLayout()
        self.side_panel = self.create_side_panel()
        self.content_area = self.create_main_content()

        self.main_layout.addWidget(self.side_panel)
        self.main_layout.addWidget(self.content_area, stretch=1)

        container = QWidget()
        container.setLayout(self.main_layout)
        self.setCentralWidget(container)

        self.viz_thread = VisualizationThread()
        self.viz_thread.topomap_update.connect(self.topomap_widget.update_data)
        self.viz_thread.start()
        
        self.partial_data = [0] * 5

        self.zensync_thread = None
        self.qr_generator_thread = None

        self.session_id = None
        self.qr_window = None

        self.db = Database()

        self.emergency_stop_button = QPushButton("EMERGENCY STOP")
        self.emergency_stop_button.setStyleSheet("""
            QPushButton {
                background-color: #d9534f;
                color: white;
                font-weight: bold;
                padding: 10px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #c9302c;
            }
        """)
        self.emergency_stop_button.clicked.connect(self.emergency_stop)
        
        self.ui_refresh_timer = QTimer()
        self.ui_refresh_timer.timeout.connect(self.process_events)
        self.ui_refresh_timer.start(20)
        
        self.thread_monitor_timer = QTimer()
        self.thread_monitor_timer.timeout.connect(self.check_threads_status)
        self.thread_monitor_timer.start(500)
        
        self.ui_response_counter = 0
        
        self.set_process_priority_high()

        # Add these lines after initializing the parent class
        self.aura_path = ""
        self.relaxation_vr_path = ""
        self.winner_index = -1
        self.simulation_mode = False

    def create_side_panel(self):
        side = QFrame()
        side.setObjectName("SidePanel")
        side.setFixedWidth(300)

        layout = QVBoxLayout(side)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        logo_label = QLabel()
        pixmap = QPixmap("C:/Users/Victor Valencia/Documents/Unity/RelaxationVR/Python/expoosaka_gui-main/src/assets/logo_expo2025.png")
        pixmap = pixmap.scaled(220, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        logo_label.setPixmap(pixmap)
        logo_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(logo_label)

        # Add path selection section
        paths_group = QFrame()
        paths_group.setStyleSheet("""
            QFrame {
                background-color: #f8f9fa;
                border-radius: 10px;
                padding: 10px;
            }
        """)
        paths_layout = QVBoxLayout(paths_group)
        
        # Aura path section
        aura_layout = QVBoxLayout()
        self.aura_path_label = QLabel(f"Aura Path: {self.aura_path}")
        self.aura_path_label.setWordWrap(True)
        aura_path_btn = QPushButton("Set Aura Path")
        aura_path_btn.clicked.connect(self.set_aura_path)
        aura_layout.addWidget(self.aura_path_label)
        aura_layout.addWidget(aura_path_btn)
        paths_layout.addLayout(aura_layout)
        
        # RelaxationVR path section
        vr_layout = QVBoxLayout()
        self.vr_path_label = QLabel(f"RelaxationVR Path: {self.relaxation_vr_path}")
        self.vr_path_label.setWordWrap(True)
        vr_path_btn = QPushButton("Set RelaxationVR Path")
        vr_path_btn.clicked.connect(self.set_relaxation_vr_path)
        vr_layout.addWidget(self.vr_path_label)
        vr_layout.addWidget(vr_path_btn)
        paths_layout.addLayout(vr_layout)
        
        layout.addWidget(paths_group)

        channels_layout = QHBoxLayout()
        channels_label = QLabel("N° de Canales:")
        channels_label.setStyleSheet("color: #083d5c;")
        self.channels_spinbox = QSpinBox()
        self.channels_spinbox.setRange(1, 8)
        self.channels_spinbox.setValue(8)
        channels_layout.addWidget(channels_label)
        channels_layout.addWidget(self.channels_spinbox)
        layout.addLayout(channels_layout)

        # Add duration control section
        duration_container = QWidget()
        duration_layout = QVBoxLayout(duration_container)
        
        # Central videos duration
        central_duration_layout = QHBoxLayout()
        central_duration_label = QLabel("Central Videos Duration (s):")
        central_duration_label.setStyleSheet("color: #083d5c;")
        self.duration_spinbox = QSpinBox()
        self.duration_spinbox.setRange(1, 60)
        self.duration_spinbox.setValue(15)  # Default value
        self.duration_spinbox.valueChanged.connect(self.on_duration_changed)
        central_duration_layout.addWidget(central_duration_label)
        central_duration_layout.addWidget(self.duration_spinbox)
        duration_layout.addLayout(central_duration_layout)
        
        # Winner video duration
        winner_duration_layout = QHBoxLayout()
        winner_duration_label = QLabel("Winner Video Duration (s):")
        winner_duration_label.setStyleSheet("color: #083d5c;")
        self.winner_duration_spinbox = QSpinBox()
        self.winner_duration_spinbox.setRange(1, 60)
        self.winner_duration_spinbox.setValue(15)  # Default value
        self.winner_duration_spinbox.valueChanged.connect(self.on_winner_duration_changed)
        winner_duration_layout.addWidget(winner_duration_label)
        winner_duration_layout.addWidget(self.winner_duration_spinbox)
        duration_layout.addLayout(winner_duration_layout)
        
        layout.addWidget(duration_container)

        # Add simulation mode checkbox
        simulation_container = QWidget()
        simulation_layout = QHBoxLayout(simulation_container)
        simulation_label = QLabel("Live Stream:")
        simulation_label.setStyleSheet("color: #083d5c;")
        self.simulation_checkbox = QCheckBox()
        self.simulation_checkbox.setChecked(False)
        self.simulation_checkbox.stateChanged.connect(self.on_simulation_changed)
        simulation_layout.addWidget(simulation_label)
        simulation_layout.addWidget(self.simulation_checkbox)
        layout.addWidget(simulation_container)

        # Agregar el botón Best Video
        self.btn_best_video = QPushButton("Play Best Video")
        self.btn_best_video.clicked.connect(self.send_best_video_trigger)
        self.btn_best_video.setEnabled(True)
        self.btn_best_video.setStyleSheet("""
            QPushButton {
                background-color: #17a2b8;
                color: white;
                padding: 8px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #138496;
            }
        """)
        layout.addWidget(self.btn_best_video)

        # Después agregar el botón Replay Winner existente
        self.btn_replay_winner = QPushButton("Replay Winner Video")
        self.btn_replay_winner.clicked.connect(self.replay_winner_video)
        self.btn_replay_winner.setEnabled(False)  # Disabled by default
        self.btn_replay_winner.setStyleSheet("""
            QPushButton {
                background-color: #28a745;
                color: white;
                padding: 8px;
                border-radius: 5px;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QPushButton:hover:!disabled {
                background-color: #218838;
            }
        """)
        layout.addWidget(self.btn_replay_winner)

        self.btn_launch_programs = QPushButton("Launch Programs")
        self.btn_launch_programs.clicked.connect(self.on_launch_programs)
        layout.addWidget(self.btn_launch_programs)

        self.btn_start_carrusel = QPushButton("Start Carrusel")
        self.btn_start_carrusel.clicked.connect(self.on_start_carrusel)
        layout.addWidget(self.btn_start_carrusel)

        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.on_close)
        layout.addWidget(self.btn_close)

        self.emergency_stop_button = QPushButton("EMERGENCY STOP")
        self.emergency_stop_button.setStyleSheet("""
            QPushButton {
                background-color: #d9534f;
                color: white;
                font-weight: bold;
                padding: 10px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #c9302c;
            }
        """)
        self.emergency_stop_button.clicked.connect(self.emergency_stop)

        layout.addStretch(1)
        return side

    def create_main_content(self):
        content = QWidget()
        main_vlayout = QVBoxLayout(content)
        main_vlayout.setContentsMargins(30, 30, 30, 30)
        main_vlayout.setSpacing(25)

        title_container = QFrame()
        title_container.setStyleSheet("""
            QFrame {
                background-color: white;
                border-radius: 15px;
                padding: 20px;
            }
        """)
        title_layout = QVBoxLayout(title_container)
        
        self.label_title = QLabel("Immersive Relaxation Hub")
        self.label_title.setFont(QFont("Segoe UI", 24, QFont.Bold))
        self.label_title.setStyleSheet("color: #2c3e50;")
        
        self.label_message = QLabel("Ready to launch programs and start carrusel.")
        self.label_message.setFont(QFont("Segoe UI", 12))
        self.label_message.setStyleSheet("color: #7f8c8d;")
        
        title_layout.addWidget(self.label_title)
        title_layout.addWidget(self.label_message)
        
        main_vlayout.addWidget(title_container)

        progress_container = QFrame()
        progress_container.setStyleSheet("""
            QFrame {
                background-color: white;
                border-radius: 15px;
                padding: 15px;
            }
        """)
        progress_layout = QVBoxLayout(progress_container)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        progress_layout.addWidget(self.progress_bar)
        main_vlayout.addWidget(progress_container)

        results_container = QFrame()
        results_container.setStyleSheet("""
            QFrame {
                background-color: white;
                border-radius: 15px;
                padding: 20px;
                border: 1px solid #e0e0e0;
            }
        """)
        results_layout = QHBoxLayout(results_container)

        viz_container = QFrame()
        viz_layout = QVBoxLayout(viz_container)

        topomap_container = QFrame()
        topomap_container.setStyleSheet("""
            QFrame {
                background-color: #f8f9fa;
                border-radius: 10px;
                padding: 10px;
            }
        """)
        topomap_layout = QVBoxLayout(topomap_container)
        self.topomap_widget.setMinimumHeight(200)
        topomap_layout.addWidget(self.topomap_widget)
        
        bottom_container = QFrame()
        bottom_container.setStyleSheet("""
            QFrame {
                background-color: #f8f9fa;
                border-radius: 10px;
                padding: 10px;
            }
        """)
        bottom_layout = QVBoxLayout(bottom_container)
        self.canvas.setMinimumHeight(250)
        bottom_layout.addWidget(self.canvas)
        
        viz_layout.addWidget(topomap_container, stretch=40)
        viz_layout.addWidget(bottom_container, stretch=60)

        table_container = QFrame()
        table_container.setStyleSheet("""
            QFrame {
                background-color: #f8f9fa;
                border-radius: 10px;
                padding: 10px;
            }
        """)
        table_layout = QVBoxLayout(table_container)
        table_layout.addWidget(self.table_frame)

        results_layout.addWidget(viz_container, stretch=80)
        results_layout.addWidget(table_container, stretch=20)

        main_vlayout.addWidget(results_container)

        content.setLayout(main_vlayout)
        return content

    def set_aura_path(self):
        from PyQt5.QtWidgets import QFileDialog
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Aura Executable",
            "",
            "Executable files (*.exe)"
        )
        if file_path:
            self.aura_path = file_path
            self.aura_path_label.setText(f"Aura Path: {file_path}")

    def set_relaxation_vr_path(self):
        from PyQt5.QtWidgets import QFileDialog
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select RelaxationVR Executable",
            "",
            "Executable files (*.exe)"
        )
        if file_path:
            self.relaxation_vr_path = file_path
            self.vr_path_label.setText(f"RelaxationVR Path: {file_path}")

    def on_launch_programs(self):
        self.label_message.setText("Launching Programs...")
        try:
            if not self.simulation_mode:
                if not self.aura_path or not self.relaxation_vr_path:
                    self.label_message.setText("Error: Please set both Aura and RelaxationVR paths first!")
                    return
                subprocess.Popen([self.aura_path])
            
            if not self.relaxation_vr_path:
                self.label_message.setText("Error: Please set RelaxationVR path!")
                return
            
            subprocess.Popen([self.relaxation_vr_path])
            self.label_message.setText("Programs launched (asynchronously).")
        except Exception as e:
            self.label_message.setText(f"Error launching programs: {e}")

    def on_start_carrusel(self):
        try:
            if hasattr(self, 'zensync_thread') and self.zensync_thread and self.zensync_thread.isRunning():
                self.label_message.setText("Carrusel already running!")
                return
            
            self.cleanup_zensync_thread()
            
            num_channels = self.channels_spinbox.value()
            self.session_id = f"session_{int(time.time())}"  # Usar timestamp como ID
            
            # Configurar nuevo thread
            self.zensync_thread = ZenSyncThread(num_channels)
            self.zensync_thread.use_simulation = self.simulation_mode
            
            # Set the video durations from the spinboxes
            if hasattr(self, 'duration_spinbox'):
                self.zensync_thread.DURACION_VIDEOS_CENTRALES = self.duration_spinbox.value()
            if hasattr(self, 'winner_duration_spinbox'):
                self.zensync_thread.DURACION_VIDEO_GANADOR = self.winner_duration_spinbox.value()
            
            # Conectar señales
            self.zensync_thread.status_message.connect(self.actualizar_mensaje)
            self.zensync_thread.progress_update.connect(self.progress_bar.setValue)
            self.zensync_thread.partial_result.connect(self.on_partial_result)
            self.zensync_thread.final_results.connect(self.on_final_results)
            self.zensync_thread.topomap_data.connect(self.topomap_widget.update_data)
            
            # Limpiar resultados anteriores
            self.btn_start_carrusel.setEnabled(False)
            for row in range(5):
                self.table_resultados.setItem(row, 1, QTableWidgetItem(""))
            self.partial_data = [0] * 5
            self.update_line_chart()
            
            # Iniciar thread
            self.zensync_thread.start(QThread.LowPriority)
            
            if self.simulation_mode:
                self.label_message.setText("Carrusel started in simulation mode...")
            else:
                self.label_message.setText("Carrusel started. Processing videos...")
            
        except Exception as e:
            self.label_message.setText(f"Error starting carrusel: {str(e)}")
            self.btn_start_carrusel.setEnabled(True)

    def on_close(self):
        self.label_message.setText("Closing external programs...")
        if hasattr(self, 'zensync_thread') and self.zensync_thread:
            self.zensync_thread.stop()
        if hasattr(self, 'viz_thread') and self.viz_thread:
            self.viz_thread.stop()
            self.viz_thread.wait()
        if hasattr(self, 'qr_window') and self.qr_window:
            self.qr_window.close()
        try:
            subprocess.call(["taskkill", "/IM", "Aura.exe", "/F"])
            subprocess.call(["taskkill", "/IM", "ZenSync.exe", "/F"])
            self.label_message.setText("External programs closed successfully.")
        except Exception as e:
            print(f"Error closing external programs: {e}")
            self.label_message.setText(f"Error closing external programs: {str(e)}")

    def closeEvent(self, event):
        reply = QMessageBox.question(
            self, 
            'Confirm Exit',
            'Are you sure you want to exit?',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.on_close()
            event.accept()
        else:
            event.ignore()

    def actualizar_mensaje(self, msg):
        self.label_message.setText(msg)
        print(msg)

    def on_partial_result(self, video_idx, avg_val):
        """Maneja los resultados parciales de cada video."""
        try:
            if 0 <= video_idx < 5:
                # Actualizar la tabla
                self.table_resultados.setItem(video_idx, 1, QTableWidgetItem(f"{avg_val:.3f}"))
                # Actualizar los datos para la gráfica
                self.partial_data[video_idx] = avg_val
                # Actualizar la gráfica
                self.update_line_chart()
                # Procesar eventos para mantener la UI responsiva
                QApplication.processEvents()
                print(f"[DEBUG] Video {video_idx + 1} resultado parcial: {avg_val:.3f}")
        except Exception as e:
            print(f"[DEBUG] Error en on_partial_result: {e}")

    def on_final_results(self, videos_avg, winner_index):
        try:
            # Store winner index for replay functionality
            self.winner_index = winner_index
            # Enable replay button if we have a valid winner
            self.btn_replay_winner.setEnabled(0 <= winner_index < 5)
            
            # Asegurar que la barra de progreso esté al 100%
            self.progress_bar.setValue(100)
            QApplication.processEvents()
            
            # Actualizar la gráfica con el ganador
            self.update_line_chart(winner_index)
            
            # Guardar resultados en la base de datos
            try:
                self.save_scores_to_db(videos_avg)
                self.label_message.setText(f"Results saved. Session ID: {self.session_id}")
            except Exception as e:
                print(f"Error saving to database: {e}")
                self.label_message.setText(f"Error saving results: {str(e)}")
            
            # Procesar eventos para mantener la UI responsiva
            QApplication.processEvents()
            
            # Resaltar ganador en la tabla
            if 0 <= winner_index < 5:
                try:
                    for row in range(5):
                        if row == winner_index:
                            # Resaltar ganador
                            self.table_resultados.item(row, 0).setBackground(QColor(144, 238, 144))  # Verde claro
                            self.table_resultados.item(row, 1).setBackground(QColor(144, 238, 144))
                        else:
                            # Restaurar color normal para los demás
                            self.table_resultados.item(row, 0).setBackground(QColor(255, 255, 255))
                            self.table_resultados.item(row, 1).setBackground(QColor(255, 255, 255))
                except Exception as e:
                    print(f"Error highlighting winner: {e}")
            
            # Procesar eventos para mantener la UI responsiva
            QApplication.processEvents()
            
            # QR deshabilitado temporalmente
            # self.show_qr_delayed(self.session_id)
            
            # Habilitar botón de inicio de carrusel
            self.btn_start_carrusel.setEnabled(True)
            QApplication.processEvents()
            
            # Limpiar adecuadamente el hilo ZenSync para permitir nuevos inicios
            self.cleanup_zensync_thread()
            
        except Exception as e:
            print(f"Error in on_final_results: {e}")
            self.label_message.setText(f"Error processing final results: {str(e)}")
            
            # QR deshabilitado temporalmente
            # self.show_qr_delayed(self.session_id)
            
            # Asegurar que el botón esté habilitado incluso en caso de error
            self.btn_start_carrusel.setEnabled(True)
            QApplication.processEvents()
            
            # Asegurar la limpieza del hilo incluso en caso de error
            self.cleanup_zensync_thread()

    # QR deshabilitado temporalmente
    # def show_qr_delayed(self, session_id):
    #     ...

    # QR deshabilitado temporalmente
    # def display_qr(self, qr_path, url):
    #     ...

    # QR deshabilitado temporalmente
    # def _create_and_show_qr_window(self, qr_path, url):
    #     ...

    # def handle_qr_error(self, error_msg):
    #     ...

    def update_line_chart(self, final_winner=-1):
        try:
            self.ax.clear()
            x = np.array([1, 2, 3, 4, 5])  # Mantener etiquetas del 1 al 5 para el eje X
            y = np.array(self.partial_data)
            self.ax.plot(
                x, y,
                marker='o', linewidth=2, color='royalblue', alpha=0.9,
                label='Relax Index'
            )
            self.ax.fill_between(x, y, color='royalblue', alpha=0.1)
            if 0 <= final_winner < 5:  # Índice del ganador (0-4)
                wx = final_winner + 1  # Posición en el eje X (1-5)
                wy = self.partial_data[final_winner]
                self.ax.scatter(wx, wy, s=120, c='red', marker='*', label='Winner')
            self.ax.set_title("ZenSync Progress (Videos 1..5)")
            self.ax.set_xlabel("Video")
            self.ax.set_ylabel("Relax Index")
            self.ax.grid(True)
            if final_winner != -1:
                self.ax.legend()
            self.canvas.draw_idle()
        except Exception as e:
            print(f"Error in update_line_chart: {e}")

    def save_scores_to_db(self, videos_avg):
        try:
            # Asegurarse de que videos_avg tenga al menos 5 elementos
            if len(videos_avg) < 5:
                print("[DEBUG] videos_avg tiene menos de 5 elementos, completando con ceros.")
                videos_avg = videos_avg + [0.0] * (5 - len(videos_avg))
            
            # Usar solo los primeros 5 elementos
            videos_to_save = videos_avg[:5]
            
            # Determinar el índice del ganador
            winner_idx = videos_to_save.index(max(videos_to_save)) if videos_to_save else -1
            
            # Intentar guardar en la base de datos con reintentos
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    self.session_id = self.db.save_session(videos_to_save, winner_idx)
                    print(f"[DEBUG] Resultados guardados en DB. Session ID: {self.session_id}")
                    return True
                except Exception as e:
                    print(f"Attempt {attempt + 1}/{max_retries} failed: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(2)  # Esperar 2 segundos antes de reintentar
                    else:
                        raise  # Re-lanzar la excepción después del último intento
        except Exception as e:
            print(f"Error saving to database: {e}")
            return False

    def process_events(self):
        for _ in range(3):
            QApplication.processEvents()
        self.ui_response_counter += 1
    
    def check_threads_status(self):
        current_counter = self.ui_response_counter
        self.ui_response_counter = 0
        if hasattr(self, 'zensync_thread') and self.zensync_thread and self.zensync_thread.isRunning():
            for _ in range(10):
                QApplication.processEvents()
    
    def emergency_stop(self):
        try:
            self.label_message.setText("EMERGENCY STOP ACTIVATED - Stopping all processes...")
            if hasattr(self, 'zensync_thread') and self.zensync_thread and self.zensync_thread.isRunning():
                self.zensync_thread.running = False
                self.zensync_thread.terminate()
                self.zensync_thread.wait(1000)
                if self.zensync_thread.isRunning():
                    print("Forzando terminación del hilo ZenSync")
                    self.zensync_thread.terminate()
                    self.zensync_thread.wait(500)
            if hasattr(self, 'viz_thread') and self.viz_thread and self.viz_thread.isRunning():
                self.viz_thread.stop()
                self.viz_thread.terminate()
                self.viz_thread.wait(1000)
                if self.viz_thread.isRunning():
                    print("Forzando terminación del hilo de visualización")
                    self.viz_thread.terminate()
                    self.viz_thread.wait(500)
            if hasattr(self, 'qr_generator_thread') and self.qr_generator_thread and self.qr_generator_thread.isRunning():
                self.qr_generator_thread.terminate()
                self.qr_generator_thread.wait(1000)
            if hasattr(self, 'qr_window') and self.qr_window:
                try:
                    self.qr_window.close()
                    self.qr_window = None
                except:
                    pass
            self.btn_start_carrusel.setEnabled(True)
            self.btn_launch_programs.setEnabled(True)
            self.btn_best_video.setEnabled(True)
            import gc
            gc.collect()
            for _ in range(10):
                QApplication.processEvents()
            self.label_message.setText("Emergency stop completed. You can start a new session.")
        except Exception as e:
            print(f"Error during emergency stop: {e}")
            self.label_message.setText(f"Error during emergency stop: {str(e)}")
            self.btn_start_carrusel.setEnabled(True)
            self.btn_launch_programs.setEnabled(True)
            self.btn_best_video.setEnabled(True)

    def set_process_priority_high(self):
        try:
            import psutil
            process = psutil.Process(os.getpid())
            if hasattr(process, "nice"):
                process.nice(psutil.HIGH_PRIORITY_CLASS)
            print("Prioridad del proceso principal establecida como alta")
        except Exception as e:
            print(f"No se pudo establecer la prioridad del proceso: {e}")

    # Añadir este nuevo método para limpiar correctamente el hilo ZenSync
    def cleanup_zensync_thread(self):
        """Método para limpiar correctamente el hilo ZenSync"""
        try:
            if hasattr(self, 'zensync_thread') and self.zensync_thread:
                if self.zensync_thread.isRunning():
                    print("[DEBUG] Terminando hilo ZenSync que sigue en ejecución")
                    self.zensync_thread.running = False
                    self.zensync_thread.quit()
                    self.zensync_thread.wait(1000)  # Esperar hasta 1 segundo para que termine
                    
                    if self.zensync_thread.isRunning():
                        print("[DEBUG] Forzando terminación del hilo ZenSync")
                        self.zensync_thread.terminate()
                        self.zensync_thread.wait(500)
                
                # Eliminar la referencia al hilo para permitir que se libere la memoria
                print("[DEBUG] Limpiando referencia al hilo ZenSync")
                self.zensync_thread = None
                
                # Realizar una limpieza de memoria
                import gc
                gc.collect()
        except Exception as e:
            print(f"[DEBUG] Error limpiando hilo ZenSync: {e}")

    def on_simulation_changed(self, state):
        """Handle simulation mode checkbox changes"""
        self.simulation_mode = bool(state)
        if self.simulation_mode:
            self.aura_path_label.setEnabled(False)
            self.btn_best_video.setEnabled(True)  # Mantener habilitado en modo simulación
            self.label_message.setText("Simulation mode enabled - AURA not required")
        else:
            self.aura_path_label.setEnabled(True)
            self.btn_best_video.setEnabled(True)  # Mantener habilitado en modo normal
            self.label_message.setText("Simulation mode disabled - AURA required")

    def replay_winner_video(self):
        """Replay the winner video by sending appropriate triggers"""
        if self.winner_index < 0:
            self.label_message.setText("No winner video available to replay")
            return

        try:
            # Enviar trigger de inicio y fadein
            trigger_outlet.push_sample([f"Start_video_{self.winner_index + 1}"])
            time.sleep(0.5)
            trigger_outlet.push_sample(["fadein"])
            self.label_message.setText(f"Reproduciendo video ganador {self.winner_index + 1}")
            
            # Usar la duración configurada del video ganador
            duration = self.winner_duration_spinbox.value() if hasattr(self, 'winner_duration_spinbox') else 15
            
            # Programar fadeout después de la duración del video
            QTimer.singleShot(duration * 1000, 
                             lambda: self._end_replay_winner())
        except Exception as e:
            self.label_message.setText(f"Error reproduciendo ganador: {str(e)}")

    def _end_replay_winner(self):
        try:
            trigger_outlet.push_sample(["fadeout"])
            self.label_message.setText("Reproducción del ganador completada")
        except Exception as e:
            self.label_message.setText(f"Error finalizando reproducción: {str(e)}")

    def send_best_video_trigger(self):
        """Envía el trigger para reproducir el mejor video sin necesidad de un ganador específico"""
        try:
            # Enviar trigger de best_video
            trigger_outlet.push_sample(["best_video"])
            self.label_message.setText("Best video trigger sent")
            
            # Usar la duración configurada del video ganador
            duration = self.winner_duration_spinbox.value() if hasattr(self, 'winner_duration_spinbox') else 15
            
            # Programar fadeout después de la duración configurada
            QTimer.singleShot(duration * 1000, 
                             lambda: self._end_best_video())
        except Exception as e:
            self.label_message.setText(f"Error sending best video trigger: {str(e)}")

    def _end_best_video(self):
        """Finaliza la reproducción del mejor video"""
        try:
            trigger_outlet.push_sample(["fadeout"])
            self.label_message.setText("Best video playback completed")
        except Exception as e:
            self.label_message.setText(f"Error ending best video: {str(e)}")

    def set_participant_id(self, participant_id):
        self.participant_id = participant_id
        try:
            # Usar ruta absoluta y asegurar que sea válida
            base_path = os.path.abspath(os.getcwd())
            self.participant_folder = os.path.join(base_path, f"participant_{participant_id}")
            
            # Crear la carpeta con manejo de errores
            if not os.path.exists(self.participant_folder):
                os.makedirs(self.participant_folder, exist_ok=True)
                print(f"Carpeta creada exitosamente en: {self.participant_folder}")
            
            # Verificar permisos de escritura
            test_file = os.path.join(self.participant_folder, "test.txt")
            try:
                with open(test_file, 'w') as f:
                    f.write("test")
                os.remove(test_file)
                print(f"Permisos de escritura verificados en: {self.participant_folder}")
            except Exception as e:
                raise Exception(f"No hay permisos de escritura en la carpeta: {str(e)}")
            
        except Exception as e:
            print(f"Error al crear la carpeta del participante: {str(e)}")
            # Intentar crear en el escritorio como alternativa
            try:
                desktop = os.path.join(os.path.expanduser("~"), "Desktop")
                self.participant_folder = os.path.join(desktop, f"participant_{participant_id}")
                os.makedirs(self.participant_folder, exist_ok=True)
                print(f"Carpeta creada en el escritorio: {self.participant_folder}")
            except Exception as e2:
                print(f"Error al crear carpeta en el escritorio: {str(e2)}")

    def on_duration_changed(self, value):
        """Handle duration change and update ZenSyncThread's duration"""
        try:
            if hasattr(self, 'zensync_thread') and self.zensync_thread:
                self.zensync_thread.DURACION_VIDEOS_CENTRALES = value
                self.label_message.setText(f"Video duration set to {value} seconds")
            else:
                # Store the value for when the thread is created
                self.video_duration = value
        except Exception as e:
            print(f"Error updating duration: {e}")
            self.label_message.setText(f"Error updating duration: {str(e)}")

    def on_winner_duration_changed(self, value):
        """Handle winner video duration change and update ZenSyncThread's duration"""
        try:
            if hasattr(self, 'zensync_thread') and self.zensync_thread:
                self.zensync_thread.DURACION_VIDEO_GANADOR = value
                self.label_message.setText(f"Winner video duration set to {value} seconds")
            else:
                # Store the value for when the thread is created
                self.winner_video_duration = value
        except Exception as e:
            print(f"Error updating winner video duration: {e}")
            self.label_message.setText(f"Error updating winner video duration: {str(e)}")

# Hilo de generación de QR en segundo plano
"""
QR deshabilitado temporalmente: se eliminó el hilo QRGeneratorThread.
"""

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    window.setWindowState(window.windowState() | Qt.WindowMaximized)
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
