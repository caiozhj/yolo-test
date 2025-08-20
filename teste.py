import cv2
import mediapipe as mp
import numpy as np
from collections import defaultdict
import os

class MesaOcupacaoDetector:
    def __init__(self):
        # Inicializar MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Configuração das mesas (coordenadas normalizadas [x1, y1, x2, y2])
        self.mesas = {
            1: [0.1, 0.1, 0.3, 0.4],
            2: [0.4, 0.1, 0.6, 0.4],
            3: [0.7, 0.1, 0.9, 0.4],
            4: [0.1, 0.6, 0.3, 0.9],
            5: [0.4, 0.6, 0.6, 0.9],
            6: [0.7, 0.6, 0.9, 0.9]
        }
        
        self.ocupacao_mesas = defaultdict(bool)
        self.historico_ocupacao = defaultdict(list)
    
    def pessoa_na_mesa(self, landmarks, mesa_coords):
        """Verifica se há uma pessoa dentro da área da mesa"""
        if not landmarks:
            return False
        
        pontos_chave = [
            self.mp_pose.PoseLandmark.NOSE,
            self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
            self.mp_pose.PoseLandmark.LEFT_HIP,
            self.mp_pose.PoseLandmark.RIGHT_HIP
        ]
        
        pontos_dentro = 0
        pontos_totais = 0
        
        for ponto in pontos_chave:
            try:
                landmark = landmarks.landmark[ponto]
                if landmark.visibility > 0.5:
                    pontos_totais += 1
                    if (mesa_coords[0] <= landmark.x <= mesa_coords[2] and
                        mesa_coords[1] <= landmark.y <= mesa_coords[3]):
                        pontos_dentro += 1
            except:
                continue
        
        return pontos_totais > 0 and (pontos_dentro / pontos_totais) >= 0.4
    
    def processar_frame(self, frame):
        """Processa um frame e detecta ocupação das mesas"""
        if frame is None:
            return None
            
        altura, largura = frame.shape[:2]
        frame_copy = frame.copy()
        ocupacao_atual = defaultdict(bool)
        
        # Converter BGR para RGB
        rgb_frame = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
        
        # Processar com MediaPipe
        resultados = self.pose.process(rgb_frame)
        
        # Desenhar áreas das mesas
        for mesa_id, coords in self.mesas.items():
            x1 = int(coords[0] * largura)
            y1 = int(coords[1] * altura)
            x2 = int(coords[2] * largura)
            y2 = int(coords[3] * altura)
            
            cor = (0, 255, 0)  # Verde para vazia
            texto_status = "LIVRE"
            
            if resultados.pose_landmarks:
                if self.pessoa_na_mesa(resultados.pose_landmarks, coords):
                    ocupacao_atual[mesa_id] = True
                    cor = (0, 0, 255)  # Vermelho para ocupada
                    texto_status = "OCUPADA"
            
            # Desenhar retângulo da mesa
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), cor, 3)
            cv2.putText(frame_copy, f"Mesa {mesa_id}", 
                       (x1, y1-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
            cv2.putText(frame_copy, texto_status, 
                       (x1, y2+25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 2)
        
        # Atualizar histórico
        for mesa_id in self.mesas.keys():
            self.historico_ocupacao[mesa_id].append(ocupacao_atual[mesa_id])
            if len(self.historico_ocupacao[mesa_id]) > 15:
                self.historico_ocupacao[mesa_id].pop(0)
            
            if self.historico_ocupacao[mesa_id]:
                ocupacao = sum(self.historico_ocupacao[mesa_id]) / len(self.historico_ocupacao[mesa_id]) > 0.6
                self.ocupacao_mesas[mesa_id] = ocupacao
        
        # Desenhar esqueletos se detectados
        if resultados.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame_copy, resultados.pose_landmarks, 
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                    color=(0, 255, 0), thickness=2, circle_radius=2),
                connection_drawing_spec=self.mp_drawing.DrawingSpec(
                    color=(255, 0, 0), thickness=2)
            )
        
        # Adicionar informações no canto
        y_offset = 30
        for mesa_id, ocupada in self.ocupacao_mesas.items():
            status = "OCUPADA" if ocupada else "LIVRE"
            cor = (0, 0, 255) if ocupada else (0, 255, 0)
            cv2.putText(frame_copy, f"Mesa {mesa_id}: {status}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
            y_offset += 25
        
        return frame_copy
    
    def get_estado_mesas(self):
        """Retorna o estado atual de ocupação das mesas"""
        return dict(self.ocupacao_mesas)

def processar_video(video_path, output_path=None):
    """Processa um vídeo MP4 e detecta ocupação de mesas"""
    
    # Verificar se o arquivo existe
    if not os.path.exists(video_path):
        print(f"Erro: Arquivo '{video_path}' não encontrado!")
        print(f"Diretório atual: {os.getcwd()}")
        return
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Erro ao abrir o vídeo")
        print("Possíveis causas:")
        print("1. Arquivo corrompido")
        print("2. Codec não suportado")
        print("3. Caminho incorreto")
        return
    
    # Obter informações do vídeo
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"Vídeo carregado: {video_path}")
    print(f"FPS: {fps:.2f}")
    print(f"Total de frames: {total_frames}")
    print(f"Duração: {duration:.2f} segundos")
    
    detector = MesaOcupacaoDetector()
    
    # Configurar output se especificado
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        frame_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        out = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
    
    frame_count = 0
    window_name = 'Detecção de Ocupação de Mesas'
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Fim do vídeo alcançado")
                break
            
            frame_count += 1
            print(f"Processando frame {frame_count}/{total_frames}", end='\r')
            
            # Processar frame
            frame_processado = detector.processar_frame(frame)
            
            if frame_processado is None:
                continue
            
            # Mostrar frame
            cv2.imshow(window_name, frame_processado)
            
            # Salvar frame se output especificado
            if output_path:
                out.write(frame_processado)
            
            # Controlar velocidade baseada no FPS
            delay = max(1, int(1000 / fps)) if fps > 0 else 1
            
            # Sair com 'q' ou ESC
            key = cv2.waitKey(delay) & 0xFF
            if key == ord('q') or key == 27:  # 'q' ou ESC
                print("\nInterrompido pelo usuário")
                break
                
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário (Ctrl+C)")
    except Exception as e:
        print(f"\nErro durante o processamento: {e}")
    finally:
        # Limpeza
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()
        
        # Fechar todas as janelas OpenCV
        for i in range(10):
            cv2.waitKey(1)
            cv2.destroyAllWindows()
    
    # Exibir relatório final
    print("\n" + "="*50)
    print("RELATÓRIO FINAL DE OCUPAÇÃO:")
    print("="*50)
    estado_final = detector.get_estado_mesas()
    for mesa_id, ocupada in estado_final.items():
        status = "OCUPADA" if ocupada else "LIVRE"
        cor_emoji = "🔴" if ocupada else "🟢"
        print(f"{cor_emoji} Mesa {mesa_id}: {status}")
    
    mesas_ocupadas = sum(1 for ocupada in estado_final.values() if ocupada)
    print(f"\nTotal: {mesas_ocupadas} mesas ocupadas de {len(estado_final)}")

# Exemplo de uso
if __name__ == "__main__":
    # Limpar qualquer janela OpenCV existente
    cv2.destroyAllWindows()
    
    # Processar vídeo com caminho absoluto
    video_path = '/home/caio/Documents/others/python-tests/yolo_env/code/2/v10.mp4'
    
    # Verificar se o arquivo existe antes de processar
    if os.path.exists(video_path):
        print(f"Arquivo encontrado: {video_path}")
        processar_video(video_path, 'output.mp4')
    else:
        print(f"Arquivo não encontrado: {video_path}")
        print("Tentando usar webcam...")
        # Se quiser testar com webcam, descomente a linha abaixo:
        # processar_video(0)  # 0 para webcam