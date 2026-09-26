CXX = clang++
CXXFLAGS = -std=c++17 -O3 -Icpp/libs/onnxruntime/include
LDFLAGS = -Lcpp/libs/onnxruntime/lib -lonnxruntime -lpcap

TARGET = cpp/engine
SRC = cpp/main.cpp

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	DYLD_LIBRARY_PATH=cpp/libs/onnxruntime/lib ./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
