import torch
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import logging

class CarClassifier:
    def __init__(self, model_path='weights (7).pt', save_images=False):
        """
        Инициализация классификатора автомобилей
        
        Args:
            model_path (str): Путь к файлу весов модели
            save_images (bool): Сохранять ли обработанные изображения
        """
        self.model_path = model_path
        self.save_images = save_images
        self.model = None
        self.logger = logging.getLogger(__name__)
        
        try:
            # Загружаем модель YOLO
            self.model = YOLO(model_path)
            self.logger.info(f"Модель успешно загружена из {model_path}")
        except Exception as e:
            self.logger.error(f"Ошибка загрузки модели: {e}")
            raise
    
    def predict(self, image_path):
        """
        Предсказание для изображения
        
        Args:
            image_path (str): Путь к изображению
            
        Returns:
            dict: Результаты предсказания
        """
        try:
            if self.model is None:
                raise ValueError("Модель не загружена")
            
            # Выполняем предсказание
            results = self.model(image_path)
            
            # Обрабатываем результаты
            predictions = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Получаем координаты бокса
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Получаем название класса
                        class_name = self.model.names[class_id] if hasattr(self.model, 'names') else f"class_{class_id}"
                        
                        predictions.append({
                            'class': class_name,
                            'confidence': float(confidence),
                            'bbox': [float(x1), float(y1), float(x2), float(y2)]
                        })
            
            return {
                'success': True,
                'predictions': predictions,
                'image_path': image_path
            }
            
        except Exception as e:
            self.logger.error(f"Ошибка предсказания: {e}")
            return {
                'success': False,
                'error': str(e),
                'predictions': []
            }
    
    def predict_with_visualization(self, image_path, output_path=None):
        """
        Предсказание с созданием изображения с отмеченными областями
        
        Args:
            image_path (str): Путь к изображению
            output_path (str): Путь для сохранения результата (опционально)
            
        Returns:
            dict: Результаты предсказания с путем к визуализированному изображению
        """
        try:
            if self.model is None:
                raise ValueError("Модель не загружена")
            
            # Выполняем предсказание
            results = self.model(image_path)
            
            # Загружаем оригинальное изображение
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Не удалось загрузить изображение: {image_path}")
            
            # Обрабатываем результаты и рисуем боксы
            predictions = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Получаем координаты бокса
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Получаем название класса
                        class_name = self.model.names[class_id] if hasattr(self.model, 'names') else f"class_{class_id}"
                        
                        predictions.append({
                            'class': class_name,
                            'confidence': float(confidence),
                            'bbox': [float(x1), float(y1), float(x2), float(y2)]
                        })
                        
                        # Рисуем прямоугольник
                        color = (0, 255, 0) if confidence > 0.5 else (0, 255, 255)  # Зеленый для высокой уверенности, желтый для низкой
                        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        
                        # Добавляем текст с классом и уверенностью
                        label = f"{class_name}: {confidence:.2f}"
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                        cv2.rectangle(image, (int(x1), int(y1) - label_size[1] - 10), 
                                    (int(x1) + label_size[0], int(y1)), color, -1)
                        cv2.putText(image, label, (int(x1), int(y1) - 5), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # Конвертируем изображение в base64
            import base64
            _, buffer = cv2.imencode('.jpg', image)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Сохраняем результат (опционально)
            if output_path is not None:
                cv2.imwrite(output_path, image)
            
            return {
                'success': True,
                'predictions': predictions,
                'image_path': image_path,
                'result_image_base64': image_base64,
                'result_image_path': output_path if output_path else None
            }
            
        except Exception as e:
            self.logger.error(f"Ошибка предсказания с визуализацией: {e}")
            return {
                'success': False,
                'error': str(e),
                'predictions': []
            }
    
    def analyze_image(self, image_data):
        """
        Анализ изображения из данных
        
        Args:
            image_data: Данные изображения (PIL Image или numpy array)
            
        Returns:
            dict: Результаты анализа
        """
        try:
            if self.model is None:
                raise ValueError("Модель не загружена")
            
            # Конвертируем в нужный формат если необходимо
            if isinstance(image_data, np.ndarray):
                image = Image.fromarray(image_data)
            elif isinstance(image_data, Image.Image):
                image = image_data
            else:
                raise ValueError("Неподдерживаемый формат изображения")
            
            # Выполняем предсказание
            results = self.model(image)
            
            # Обрабатываем результаты аналогично методу predict
            predictions = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        class_name = self.model.names[class_id] if hasattr(self.model, 'names') else f"class_{class_id}"
                        
                        predictions.append({
                            'class': class_name,
                            'confidence': float(confidence),
                            'bbox': [float(x1), float(y1), float(x2), float(y2)]
                        })
            
            return {
                'success': True,
                'predictions': predictions
            }
            
        except Exception as e:
            self.logger.error(f"Ошибка анализа изображения: {e}")
            return {
                'success': False,
                'error': str(e),
                'predictions': []
            }