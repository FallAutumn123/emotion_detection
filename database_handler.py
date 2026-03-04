import mysql.connector
from mysql.connector import Error  # 添加在文件顶部

class DatabaseHandler:
    def __init__(self, host, user, password, database):
        self.connection = mysql.connector.connect(
            host=host,
            user=user,
            password=password,
            database=database
        )
        self.cursor = self.connection.cursor()
        
        # 创建检测结果表（如果不存在）
        self.create_table()

    def create_table(self):
        create_table_query = """
        CREATE TABLE IF NOT EXISTS detection_results (
            id INT AUTO_INCREMENT PRIMARY KEY,
            timestamp VARCHAR(50) NOT NULL,
            bbox VARCHAR(50) NOT NULL,
            confidence FLOAT NOT NULL,
            emotion VARCHAR(20) NOT NULL,
            emotion_score FLOAT NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
        try:
            self.cursor.execute(create_table_query)
            self.connection.commit()
        except Error as e:
            print(f"创建表失败: {e}")
            raise

    def insert_record(self, timestamp, bbox, confidence, emotion, emotion_score):
        query = """
        INSERT INTO detection_results 
        (timestamp, bbox, confidence, emotion, emotion_score)
        VALUES (%s, %s, %s, %s, %s)
        """
        values = (timestamp, bbox, float(confidence), emotion, float(emotion_score))
        self.cursor.execute(query, values)
        self.connection.commit()

    def close(self):
        self.cursor.close()
        self.connection.close()