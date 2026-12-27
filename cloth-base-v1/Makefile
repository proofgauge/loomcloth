CXXFLAGS = -std=c++17 -O3 -fPIC -Wall -Wextra
all: contact.so light.so
%.so: %.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
