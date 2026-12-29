# Thong tin tung doi tuong phat hien boi Camera AI (interfaces.docx)
# class_id: 0 = TRASH, 1 = OBSTACLE, 2 = PERSON
uint8 CLASS_TRASH=0
uint8 CLASS_OBSTACLE=1
uint8 CLASS_PERSON=2

uint8 class_id
float32 confidence
int32 track_id
float32 norm_x_error
float32 x_m
float32 y_m
bool range_valid
string invalid_reason
float32 width_plane_m
bool size_valid
