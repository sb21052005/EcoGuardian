
CREATE DATABASE IF NOT EXISTS smart_bin_db;

USE smart_bin_db;


-- This stores the Name, Points, and the "Face Map" (Encoding)
CREATE TABLE IF NOT EXISTS users (
    user_id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    face_encoding LONGTEXT, -- Stores the AI face data as a JSON string
    total_points INT DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);


-- This records every time someone throws trash
CREATE TABLE IF NOT EXISTS waste_logs (
    log_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    waste_type VARCHAR(50), -- 'PLASTIC' or 'PAPER'
    points_awarded INT,
    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE SET NULL
);


SHOW TABLES;

select * from waste_logs;