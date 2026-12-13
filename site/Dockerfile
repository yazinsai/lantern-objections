FROM nginx:alpine
RUN printf 'server {\n  listen 5000;\n  root /usr/share/nginx/html;\n  gzip on;\n  gzip_types application/json text/css application/javascript;\n  location / { try_files $uri $uri/ =404; add_header Cache-Control "no-cache"; }\n}\n' > /etc/nginx/conf.d/default.conf
COPY index.html questions.html site.json /usr/share/nginx/html/
EXPOSE 5000
