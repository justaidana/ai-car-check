from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import tempfile
from werkzeug.utils import secure_filename
from car_classifier import CarClassifier
import logging

app = Flask(__name__)
CORS(app)  # Разрешаем CORS для всех доменов

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Глобальная переменная для классификатора
classifier = None

def init_classifier():
    """Инициализация классификатора при запуске приложения"""
    global classifier
    try:
        classifier = CarClassifier(model_path='weights (7).pt', save_images=False)
        logger.info("Классификатор успешно инициализирован")
    except Exception as e:
        logger.error(f"Ошибка инициализации классификатора: {e}")
        classifier = None

# Разрешенные расширения файлов
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

def allowed_file(filename):
    """Проверка разрешенного расширения файла"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/health', methods=['GET'])
def health_check():
    """Проверка состояния API"""
    return jsonify({
        'status': 'healthy',
        'classifier_loaded': classifier is not None
    })

@app.route('/analyze', methods=['POST'])
def analyze_image():
    """Анализ изображения автомобиля"""
    try:
        # Проверяем, что классификатор загружен
        if classifier is None:
            return jsonify({
                'error': 'Classifier not initialized',
                'damaged': False,
                'dirty': False
            }), 500
        
        # Проверяем наличие файла в запросе
        if 'image' not in request.files:
            return jsonify({
                'error': 'No image file provided',
                'damaged': False,
                'dirty': False
            }), 400
        
        file = request.files['image']
        
        # Проверяем, что файл выбран
        if file.filename == '':
            return jsonify({
                'error': 'No file selected',
                'damaged': False,
                'dirty': False
            }), 400
        
        # Проверяем расширение файла
        if not allowed_file(file.filename):
            return jsonify({
                'error': 'File type not allowed',
                'damaged': False,
                'dirty': False
            }), 400
        
        # Сохраняем файл во временную папку
        filename = secure_filename(file.filename)
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, filename)
        file.save(temp_path)
        
        try:
            # Анализируем изображение с визуализацией
            result = classifier.predict_with_visualization(temp_path)
            
            if not result.get('success', False):
                return jsonify({
                    'error': result.get('error', 'Unknown error'),
                    'damaged': False,
                    'dirty': False
                }), 500
            
            # Извлекаем результаты предсказания
            predictions = result.get('predictions', [])
            
            # Анализируем предсказания для определения статуса
            damaged = False
            dirty = False
            undamaged_found = False
            
            # Проверяем классы объектов на предмет повреждений и загрязнений
            for prediction in predictions:
                class_name = prediction.get('class', '').lower()
                confidence = prediction.get('confidence', 0)
                
                # Анализируем все объекты без ограничения по уверенности
                # Ключевые слова для неповрежденного состояния
                undamaged_keywords = ['undamaged', 'clean', 'good', 'normal', 'intact']
                # Ключевые слова для повреждений
                damage_keywords = ['damage', 'damaged', 'broken', 'crack', 'cracked', 'dent', 'dented', 
                                 'scratch', 'scratched', 'bent', 'torn', 'hole', 'rust', 'rusted']
                # Ключевые слова для загрязнений  
                dirty_keywords = ['dirty', 'mud', 'muddy', 'dust', 'dusty', 'stain', 'stained', 
                                'soil', 'soiled', 'grime', 'grimy', 'filthy', 'unclean']
                
                if any(keyword in class_name for keyword in undamaged_keywords):
                    undamaged_found = True
                elif any(keyword in class_name for keyword in damage_keywords):
                    damaged = True
                elif any(keyword in class_name for keyword in dirty_keywords):
                    dirty = True
            
            # Если явно найден undamaged класс, то damaged = False
            if undamaged_found:
                damaged = False
            
            # Логирование для отладки
            logger.info(f"Обнаруженные классы: {[p.get('class') for p in predictions]}")
            logger.info(f"undamaged_found: {undamaged_found}, damaged: {damaged}, dirty: {dirty}")
            
            # Получаем base64 изображение
            result_image_base64 = result.get('result_image_base64')
            
            # Возвращаем результат
            response = {
                'damaged': damaged,
                'dirty': dirty,
                'result_image_base64': result_image_base64,
                'details': {
                    'total_detections': len(predictions),
                    'predictions': predictions,
                    'image_path': result.get('image_path', '')
                }
            }
            
            logger.info(f"Анализ завершен: damaged={damaged}, dirty={dirty}")
            return jsonify(response)
            
        finally:
            # Удаляем временный файл
            try:
                os.remove(temp_path)
                os.rmdir(temp_dir)
            except:
                pass
                
    except Exception as e:
        logger.error(f"Ошибка при анализе изображения: {e}")
        return jsonify({
            'error': f'Internal server error: {str(e)}',
            'damaged': False,
            'dirty': False
        }), 500

if __name__ == '__main__':
    # Инициализируем классификатор при запуске
    init_classifier()
    
    # Запускаем Flask приложение
    app.run(host='0.0.0.0', port=5001, debug=True)