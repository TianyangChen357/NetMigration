podman run -d --name geoserver-osgeo -p 8080:8080 \
  -e INSTALL_EXTENSIONS=true \
  -e STABLE_EXTENSIONS=ysld,h2,web-resource,importer \
  -e PROXY_BASE_URL="http://18.224.182.107/geoserver" \
  -v geoserver_data:/opt/geoserver_data \
  -v geoserver_config:/opt/config \
  -v geoserver_web_inf:/usr/local/tomcat/webapps/geoserver/WEB-INF \
  docker.osgeo.org/geoserver:2.27.x
  
  
  
# 1. Enable linger for the ubuntu user to allow user services to run without an active login session
sudo loginctl enable-linger ubuntu

# 2. Create the user systemd directory if it doesn’t exist
mkdir -p ~/.config/systemd/user

# 3. Move the generated service file into place
mv ~/container-geoserver-osgeo.service ~/.config/systemd/user/

# 4. Reload user systemd so it sees the new service
systemctl --user daemon-reload

# 5. Enable and start the service immediately
systemctl --user enable --now container-geoserver-osgeo.service

# 6. Confirm it’s running
systemctl --user status container-geoserver-osgeo.service

# Install Java 17 and Tomcat 10
sudo apt install openjdk-17-jdk tomcat10 -y

# 1) Change only the HTTP connector line
sudo sed -i 's/Connector port="8080"/Connector port="8081"/' /etc/tomcat10/server.xml

# 2) Restart Tomcat
sudo systemctl restart tomcat10

sudo sed -i 's/Connector port="8080"/Connector port="8081"/' /etc/tomcat10/server.xml

sudo grep 'Connector port' /etc/tomcat10/server.xml
    <Connector port="8081" protocol="HTTP/1.1"
    <Connector port="8443" protocol="org.apache.coyote.http11.Http11NioProtocol"
92NTM83


cd /var/www/html

cd /var/www/html
ls
sudo mkdir lab_test
cd lab_test

sudo nano lab.html